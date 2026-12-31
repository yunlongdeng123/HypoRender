"""One extra feature per Gaussian: viewing direction in actor coordinates vs time."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common_probe import *
from temporal import folds
def direction(b,actor,key):
    s=b.rolling.rows[key];j=b.bank.index[actor]
    cam=c.test.view(*key,np.asarray(s['c2w']),s['t'],False)
    with p.torch.no_grad():
        x,q,avail=b.bank.pose_for(cam)
        assert avail[j]
        v=(s['centre']-x[j]).numpy()@p.rp.rotation(q[j].numpy())
        return v/np.linalg.norm(v)
def normalize(z,train):
    a,b=z[train].min(),z[train].max()
    assert b-a>1.e-8
    return np.clip(2*(z-a)/(b-a)-1,-1,1).astype('f')
def main(tag):
    group='left_only'
    b,m,actor,cache,data=context(tag,group)
    frames=[];dirs=[]
    for rec,key,body,native,gt in data:
        dirs.append(direction(b,actor,key))
        cloud=project(cache,b,m,key,actor,rec['xyxy'])
        A,B,T,R=c.sparse(cloud,body);del B
        frames.append((key[0],A,gt.astype('f')-native,native))
    log('project',tag)
    dates=np.asarray([f[0] for f in frames])
    dirs=np.asarray(dirs,dtype='d')
    stats=[];values={int(t):{} for t in dates}
    for mode in ('inter','block'):
        for train,test in folds(dates,mode):
            # Train only. Refit constant colors with the same 16 iterations.
            mm=np.stack([np.asarray(f[1].sum(0)).ravel() for f in frames])
            mass=sum(mm[i] for i in train)
            coef=.45/(mass[:,None]+1);a=np.zeros((len(mass),3),'f')
            for _ in range(16):
                g=np.zeros_like(a)
                for i in train:
                    t,A,Y,_=frames[i];g+=A.T@(Y-A@a)
                a+=coef*(g-a)
                np.clip(a,-63.75,63.75,out=a)
            residual={i:frames[i][2]-frames[i][1]@a for i in train}
            cen=dirs[train].mean(0)
            axis=np.linalg.svd(dirs[train]-cen,full_matrices=False)[2][0]
            z=(dirs-cen)@axis
            stat=dict(mode=mode,train=dates[train].tolist(),test=dates[test].tolist(),
                cosine_time=abs(float(np.corrcoef(z[train],dates[train])[0,1])),
                span_deg=float(np.degrees(np.arccos(np.clip(dirs[train]@dirs[train].T,-1.,1.))).max()))
            stats.append(stat)
            for key,signal in [('view',normalize(z,train)),('time',normalize(dates.astype('d'),train))]:
                mu=sum(mm[i]*signal[i] for i in train)/np.maximum(mass,1e-8)
                ht=signal[:,None]-mu
                rate=.45/(1+sum(mm[i]*ht[i]**2 for i in train))[:,None]
                u=np.zeros_like(a)
                bound=(63.75-np.abs(a))/(1+np.abs(mu[:,None]))
                for _ in range(16):
                    g=np.zeros_like(u)
                    for i in train:
                        A=frames[i][1];w=ht[i,:,None]
                        g+=w*(A.T@(residual[i]-A@(u*w)))
                    u+=rate*(g-u)
                    np.clip(u,-bound,bound,out=u)
                for i in test:
                    t,A,_,native=frames[i]
                    values[t][mode+'_dc']=image(native+A@a)
                    values[t][mode+'_'+key]=image(native+A@(a+u*ht[i,:,None]))
            log(tag,mode,len(train))
    emit(tag,group,'angle',values,stats,[Path(__file__),BASE/'temporal.py'])
if __name__=='__main__':start(sys.argv[2]);main(sys.argv[1])
