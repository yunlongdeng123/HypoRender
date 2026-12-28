"""Aggregate front-to-back near-field static attenuation in one fixed, independently measured beam set."""
from pathlib import Path
import sys, gzip
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/k) for k in ['s1_nearfield_20261227','s1_d_hires_20261227','s1_registration_20261227']]
from trace import projected,p,fac,seed,pose,job,r0,pt,world
from fixed import read,sha,save,W
import numpy as np
from scipy.special import expit
folder=W/here.name
ids=np.asarray(read(here/'plan.json')['ids'])
assert len(p)==51 and seed in ids
def extract(path,tag):
    import torch
    assert path.relative_to(folder)
    m=read(path.with_suffix('.pt.json'))
    assert sha(path)==m['sha256'] and m['bytes']==path.stat().st_size and m['step']==int(tag[1:])*1000
    with gzip.open(path,'rb') as f: a=torch.load(f,map_location='cpu',weights_only=False)
    return {'lineage':a['static'][14]['sgcm_lineage_v1']['lineage_ids'].numpy(),
      'uid':a['unique_rows']['static']['uid'].numpy(),'digest':m['sha256'],
      **{k:a['static'][i].detach().numpy() for k,i in zip(['xyz','sd','q'],[1,4,5])},
      'op':a['static'][6].detach().numpy()[:,0]}
def describe(tag,path=None):
    a=extract(Path(path),tag) if path else np.load(job/(tag+'.npz'))
    uid,lin,x,sd,q,op=[a[k] for k in ['uid','lineage','xyz','sd','q','op']]
    assert np.all(np.diff(uid)>0) and len(uid)==len(lin)
    var=np.exp(sd)/fac
    alpha=expit(op)
    z=(x-pose[:3,3])@pose[:3,2]/fac
    sel=np.where((z>.2)&(z<=10)&(alpha>=1/255))[0]
    w=np.concatenate([projected(x[j],var[j],q[j],alpha[j]) for j in np.array_split(sel,max(1,1+len(sel)//12000))])
    pick=np.argsort(z[sel]);w=w[pick];sel=sel[pick]
    hit=w.max(1)>0;w=w[hit];sel=sel[hit]
    m=(w*np.cumprod(1-w,axis=0)/(1-w)).mean(1)
    full=1-np.prod(1-w,axis=0)
    assert abs(m.sum()-full.mean())<1e-6
    li=lin[sel]
    cnt=np.bincount(lin,minlength=max(ids)+1)
    stats={}
    for key,which in [('focus',[seed]),('treated',ids),('others',None)]:
        mask=(np.isin(li,which) if which is not None else ~np.isin(li,ids))
        stats[key]=dict(alive=int(cnt[which].sum()) if which is not None else len(uid)-int(cnt[ids].sum()),hit=int(mask.sum()),
                   extinction=float((1-np.prod(1-w[mask],axis=0)).mean()),mass=float(m[mask].sum()),roots=int(len(np.unique(li[mask]))))
    top=[dict(seed=int(k),mass=float(m[li==k].sum()),hit=int((li==k).sum()),alive=int(cnt[k]),in_plan=bool(k in ids)) for k in np.unique(li)]
    focus=lin==seed
    qtile=lambda x:np.percentile(x,[0,50,95,100]).tolist() if len(x) else None
    z0=world(x[focus])-pt
    if tag=='H15':
        h=np.load(job/'rays'/(r0+'.npz'))
        assert set(h['uid'])==set(uid[sel]) and len(sel)==589 and stats['focus']['hit']==588
        np.testing.assert_allclose(h['w'][np.argsort(h['uid'])],w[np.argsort(uid[sel])],atol=2e-6)
    return dict(tag=tag,source=str(a['digest']),total=len(uid),all_hit=len(sel),transmission_loss=float(full.mean()),beam_loss=full.round(6).tolist(),
        ext_q=qtile(full),stats=stats,top=sorted(top,key=lambda r:-r['mass'])[:12],focus_shift=qtile(np.linalg.norm(z0,axis=1)),
        focus_z=qtile(z0[:,2]),focus_sd=qtile(var[focus].max(1)),focus_opacity=qtile(alpha[focus]),treated_alive=int((cnt[ids]>0).sum()),
        treated_p50_p95_max=np.percentile(cnt[ids],[50,95,100]).tolist(),plan_count=cnt[ids].tolist())
if __name__=='__main__':
    pairs=[i.split('=',1) for i in sys.argv[1:]]
    for pair in pairs:
        row=describe(*pair)
        save(here/'families'/(pair[0]+'.json'),dict(row,probe=r0,beams=len(p),tool=sha(__file__),projector=sha(here.parent/'s1_nearfield_20261227/trace.py')))
        print(pair[0],row['stats']['focus'],row['all_hit'],row['transmission_loss'])

