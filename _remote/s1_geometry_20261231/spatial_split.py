"""Frozen G10, equal-count physical clone vs moment-matched spatial split.
The exposure warp, visibility order, covariance, SH direction and weights are
recomputed per child. Match total actor alpha per ray before compositing its
color change onto the real native render. Do not modify the training state.
"""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import color_split as c
from color_split import torch,rp,e,photo,sha,read,save,np,space,N,project,budget
out=N/'spatial'
def children(cache,arm):
    x,cov,alpha,long,roots,feat,axis=cache
    n=len(x)
    # Rank by intrinsic size times opacity; no access to residuals, masks or test views.
    select=np.argsort(-long*alpha,kind='stable')[:n//4]
    ids=np.r_[np.arange(n),select]
    pair=np.r_[select,np.arange(n,len(ids))]
    xyz=x.numpy()[ids].copy()
    C=cov[ids].copy();a=alpha[ids].copy()
    width,shift=(.8,.6) if arm=='split' else (1.,0.)
    a[pair]/=2*width
    g=C[pair,:,axis[ids[pair]]].copy()
    xyz[pair]+=g*shift*np.repeat(np.array([-1.,1.],'f'),len(select))[:,None]
    C[pair,:,axis[ids[pair]]]*=width
    plus,minus=np.split(xyz[pair],2)
    assert np.max(np.abs((plus+minus)*.5-x.numpy()[select]))<1e-6
    assert np.max(np.abs(C[pair,:,axis[ids[pair]]]**2+(xyz[pair]-x.numpy()[ids[pair]])**2-g**2))<1e-6
    assert float(a.max())<=1 and abs(a[pair].sum(dtype=float)*width-alpha[select].sum(dtype=float))<.01
    return torch.from_numpy(xyz),C,a,long[ids],roots[ids],feat[ids],axis[ids]

def render(cloud,body):
    n=len(cloud);h,w=body.shape;t=int(body.sum())
    pixel=np.full(body.shape,-1,'i');pixel[body]=np.arange(t)
    trans=np.empty(t,'f');replay=np.empty((t,3),'f')
    count=c.kernel(n,w,h,t,pixel.ctypes.data,cloud.ctypes.data,trans.ctypes.data,replay.ctypes.data,None,None,None,None,0)
    assert count>0
    return trans,replay
def optimize(frames,parity):
    train=[f for f in frames if f[0]['raw']%2==parity]
    test=[f for f in frames if f[0]['raw']%2!=parity]
    assert train and test
    A=c.vstack([f[1] for f in train],format='csr')
    Y=np.concatenate([f[2] for f in train])
    denom=c.lr/(np.asarray(A.sum(0)).T+c.ridge)
    a=np.zeros((A.shape[1],3),'f')
    for k in range(c.steps):
        a+=denom*(A.T@(Y-A@a)-c.ridge*a)
        a.clip(-63.75,63.75,out=a)
    for f in test:
        f.append(f[3]+f[1]@a)
def main():
    space()
    assert sys.argv[1] in ('a1','others')
    keys=N/'cohort/keys.json'
    assert sha(keys)=='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
    a,meta=rp.load('G10')
    info=read(c.out/'color.json')
    assert info['checkpoint']==meta['checkpoint'] and info['degree']==3
    app=[]
    for name in ['base','coeff']:
        f=c.out/(name+'.bin');v=info['files'][name]
        assert sha(f)==v['hash']
        app.append(np.memmap(f,'f','r',shape=tuple(v['shape'])))
    b,m,_=c.test.load()
    with torch.no_grad():
        for k in ['base_positions','base_quaternions','residual']:
            getattr(b.bank,k).copy_(torch.tensor(a[k]))
    b.bank.enabled_residual=True
    scene=photo.check_inputs()
    root=N/'F10';man=read(root/'manifest.json')
    assert man['checkpoint']==meta['checkpoint']
    out.mkdir(exist_ok=True)
    keys=[r for r in read(keys) if r['group']=='left_only']
    assert len(keys)==75
    for tag in sorted({r['actor'] for r in keys}):
        if (tag=='a1')!=(sys.argv[1]=='a1'):continue
        actor=1+int(tag[1:])
        take=a['owner']==actor
        feat=torch.tensor(np.concatenate([u[take] for u in app],axis=1)).transpose(1,2)
        cache=(*rp.prepare(a,actor),feat,a['log_sigma'][take].argmax(1))
        data=[]
        for r in keys:
            if r['actor']!=tag:continue
            key=r['raw'],r['camera'];name=e.filename(key)
            pred=e.image(root/name,man['files'][name]['native'])
            gt=e.gt_at(scene,key)
            (record,cut,body,core),=[u for u in photo.regions(scene,key) if u[0]['actor']==tag]
            assert record['pixels_480']==r['pixels_480']
            cloud=project(cache,b,m,key,actor,record['xyxy'])
            trans,replay=render(cloud,body)
            data.append((record,key,body,pred[cut][body],gt[cut][body],trans,replay))
        print(tag,'replay',len(data),budget())
        rows=[]
        for arm in ['clone','split']:
            child=children(cache,arm)
            frames=[]
            for rec,key,body,native,gt,T0,R0 in data:
                cloud=project(child,b,m,key,actor,rec['xyxy'])
                A,B,T,R=c.sparse(cloud,body)
                del B
                # Keep the original scene and actor opacity; use conditional
                # self-color only where both nodes have measurable support.
                active=(T<.99)&(T0<.99)
                gain=np.divide(1-T0,1-T,out=np.zeros_like(T),where=active)
                base=native+255*(R*gain[:,None]-R0*active[:,None])
                A.data*=np.repeat(gain,np.diff(A.indptr))
                assert np.max(np.abs(A.sum(1)))<1.001
                row=dict(**rec,arm=arm,before=len(cache[0]),after=len(child[0]),active=float(active.mean()),
                    alpha_mae=float(np.abs(T-T0).mean()),retained=float(A.data.sum(dtype='d')/(1-T0).sum(dtype='d')))
                frames.append([row,A,gt-base,base])
            print(tag,arm,'projection',budget())
            for parity in (0,1):optimize(frames,parity)
            for row,_,_,base,pred in frames:
                dest=out/(tag+'_%03d_'%row['raw']+arm+'.npy')
                values=np.rint(np.stack([base,pred])).clip(0,255).astype('B')
                assert np.isfinite(pred).all()
                if dest.exists():assert np.array_equal(np.load(dest),values)
                else:np.save(dest,values)
                rows.append(dict(**row,file=dest.name,hash=sha(dest)))
            del frames,A,_
            print(tag,arm,'complete',budget())
        save(out/(tag+'.json'),dict(rows=rows,checkpoint=meta['checkpoint'],kernel=sha(HERE/'color_weights.cpp'),
           library=sha(HERE/'color_split.py'),source=sha(Path(__file__)),steps=c.steps,ridge=c.ridge,learning_rate=c.lr))
if __name__=='__main__':main()
