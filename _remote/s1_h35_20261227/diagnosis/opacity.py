"""Single-factor, CPU-only response of expected depth to the target's opacity logit.
Diagnostic only. No checkpoint, renderer, training, labels or official scores are changed.
"""
from pathlib import Path
import sys,inspect
here=Path(__file__).resolve().parent
V=here.parent/'coord/vehicle_depth'
sys.path.insert(0,str(V))
import replay as r
from replay import np,sha,load,digest,output,samples
f=inspect.getsource(r.restore)
assert f.count("dyn['op']>=1./255")==1
env=dict(vars(r))
exec(f.replace("dyn['op']>=1./255","dyn['op']>=0."),env)
# Four fixed levels. Restoring low-opacity candidates above the cutoff matters.
levels=(1.,.5,2.,4.)
def accumulate(bins,t,gt):
    rays,w,z,tags,orig=bins
    tol=.15+.025*gt
    labels=(tags==t)
    mask=np.abs(z-gt[rays])<=tol[rays]
    acc=[]
    for solo in (False,True):
        keep=labels if solo else np.ones_like(labels)
        a=w[keep];b=rays[keep];d=z[keep]-gt[b]
        F=np.r_[0,np.bincount(b,minlength=len(gt)).cumsum()]
        weight=np.zeros_like(a,dtype=float)
        for i,j in zip(F,F[1:]):
            if i==j:continue
            tr=np.cumprod(1-a[i:j]);n=int((tr>=1e-4).sum())
            if n:weight[i:i+n]=a[i:i+n]*np.r_[1.,tr[:n-1]]
        def tot(x):return np.bincount(b,weight*x,minlength=len(gt))
        alpha=tot(1.);err=tot(d)/np.maximum(alpha,1e-6)
        ok=(abs(err)<=tol)&(alpha>=.5)
        acc.append(np.stack([ok,alpha,err,tot(labels[keep]&mask[keep]),tot(labels[keep]&(d< -tol[b])),tot(labels[keep]&(d>tol[b]))],axis=1))
    return np.stack(acc,axis=1)
def stats(data):
    d=np.concatenate(data,axis=0)
    ok=d[...,0].astype(bool)
    hit=ok.all(2)
    base=hit[:,0:1]
    result=dict(n=len(d))
    for idx,name in enumerate(('full','solo')):
        s=d[:,:,:,idx]
        ans=dict(pass_both=hit[:,:,idx].sum(0).tolist(),front_right=ok[:,:,:,idx].sum(0).tolist(),
          newly_pass=(hit&~base)[:,:,idx].sum(0).tolist(),newly_fail=(base&~hit)[:,:,idx].sum(0).tolist(),
          covered_both=(s[:,:,:,1]>=.5).all(2).sum(0).tolist(),
          surface=s[...,3].mean((0,2)).round(5).tolist(),near=s[...,4].mean((0,2)).round(5).tolist(),
          far=s[...,5].mean((0,2)).round(5).tolist())
        joint=(s[...,1]>=.5).all((1,2))
        ans['joint_n']=int(joint.sum())
        if joint.any():
            ans['mae_m']=np.abs(s[joint,...,2]).mean((0,2)).round(5).tolist()
            ans['bias_m']=s[joint,...,2].mean((0,2)).round(5).tolist()
        result[name]=ans
    return result
def main(step):
    rows,_,cert=load(step)
    state=env['restore'](step,1)
    groups={};units={};error=[]
    for k,(row,x,_) in rows.items():
        raw=row['raw'];tag=int(x['tag'][0]);a=state['dyn'][tag]
        first=a['op']
        g=digest(x);series=[]
        for mul in levels:
            a['op']=first if mul==1 else (first*mul)/(1+(mul-1)*first)
            stage=[]
            for j,cam in enumerate((1,int(x['side'][0]))):
                sp=samples(state,x['uv'][:,j],cam,raw)
                stage.append(accumulate(sp,tag,x['gt'][:,j]))
            series.append(np.stack(stage,axis=1))
        a['op']=first
        z=np.stack(series,axis=1)
        for i,prefix in enumerate(('','solo_')):
            u=z[:,0,:,i]
            covered=g[prefix+'covered'][:,:,1]
            err=abs(u[...,2]-g[prefix+'err'][:,:,1])
            error.append([int((u[...,0]!=g[prefix+'ok'][:,:,1]).sum()),float(err[covered].max(initial=0.))])
        for key in ['all',row['actor'],'focus' if row['actor'] in ('a3','a17') else 'control']:groups.setdefault(key,[]).append(z)
        if row['actor'] in ('a3','a17'):units[k]=stats([z])
    summary={k:stats(u) for k,u in groups.items()}
    print('replay',np.sum(error,0),np.max(error,0))
    assert sum(h[0] for h in error)<=3
    for k,v in summary.items():print(k,v['n'],v['full']['pass_both'],v['solo']['pass_both'],v['full']['mae_m'])
    output(here/f'opacity_{step}.json',dict(step=step,source=sha(__file__),replay=sha(r.__file__),reference=cert,
      levels=levels,baseline_flips=sum(q[0] for q in error),peak_m=max(q[1] for q in error),
      definition='Per actor. Multiply odds opacity/(1-opacity) for target only. Reproject all layers at fixed positions and poses. Count joint depth with the original coverage test. Not a training result.',
      groups=summary,units=units))
if __name__=='__main__':main(int(sys.argv[1]))

