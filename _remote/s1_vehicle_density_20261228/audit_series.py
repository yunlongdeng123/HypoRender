"""Audit the actual 25K frozen series. Never export checkpoint tensors."""
from pathlib import Path
import numpy as np, torch, os, sys, gzip, json, hashlib,gc
from scipy.special import expit
here=Path(__file__).resolve().parent
B9=here.parent/'s1_h35_20261227'
sys.path.insert(0,str(B9/'diagnosis'))
import allocation as a
from allocation import b,read,save,sha,fac,W
J=W/here.name
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
initial=read(B9/'diagnosis/allocation_25000.json')
seed=initial['timeline']['initial']
keys=list(seed)
def dist(x):
    return np.round(np.percentile(x,[10,50,90]),6).tolist() if len(x) else []
def basic(op,rad):
    k=op>.05
    return dict(n=len(op),alpha=dist(op),above5=int(k.sum()),belowHalf=int((op<.005).sum()),belowCut=int((op<1/255).sum()),
        near1=int((abs(op-.01)<.001).sum()),sigma_cm=dist(rad),sigma5_cm=dist(rad[k]),sigma1_cm=dist(rad[op>=1/255]),
        over10cm=int((rad>10).sum()),aboveSplitLowerBound=int((rad>1/fac).sum()))
def omni():
    path=a.om/'full_040000.pt'
    assert sha(path)==initial['stages']['Omni']['checkpoint']
    m=torch.load(str(path),map_location='cpu',weights_only=False,mmap=True)
    d=m['model']['models']['RigidNodes'];t=d['points_ids'].ravel().numpy()
    aliases=read(W/'scene065_edit_20261213/metric/candidates.json')['aliases']
    out={}
    for name in keys:
        ii=[int(k) for k,r in a.inst.items() if r['id']==aliases[name]]
        inds=[h['model_instance'] for h in m['roster']['RigidNodes'] if h['true_instance'] in ii]
        if len(inds)!=1:continue
        sel=t==inds[0]
        op=expit(d['_opacities'].numpy().ravel()[sel]);rad=100*np.exp(d['_scales'].numpy()[sel]).max(1)
        out[name]=dict(**basic(op,rad),idx=inds[0],track=aliases[name])
    return dict(checkpoint=sha(path),count=len(t),actors=out)
def state(n):
    p=a.path(n)/f'complete_{n:06d}.pt'
    assert sha(p)==initial['stages'][str(n)]['checkpoint']
    with (gzip.open if p.open('rb').read(2)==b'\x1f\x8b' else open)(p,'rb') as f:
        z=torch.load(f,weights_only=False,map_location='cpu')
    t=z['dynamic'];u=z['unique_rows']['dynamic'];h=z['local']['dynamic']
    l=t[14]['sgcm_lineage_v1']['lineage_ids'].numpy()
    assert t[14]['param_groups'][3]['name']=='opacity'
    return dict(step=n,tag=t[18].ravel().numpy(),birth=h['birth'].numpy(),uid=u['uid'].numpy(),lineage=l,
        logit=t[6].detach().numpy().ravel(),rad=100*np.exp(t[4].detach().numpy()).max(1)/fac,
        conf=h['confidence'].numpy(),maxuid=u['next_uid'],rejected=h['rejected_births'],
        adam=t[14]['state'][3]['exp_avg_sq'].numpy().ravel(),xyz=t[1].detach().numpy())
def calc(n,prev):
    m=state(n)
    out={};op=expit(m['logit'])
    assert np.isfinite(op).all() and np.isfinite(m['rad']).all()
    if prev:
        for k in ('uid','birth','tag','lineage'):assert np.array_equal(prev[k],m[k]),k
    for k in keys+['all']:
        s=m['tag']==(int(k[1:])+1) if k!='all' else np.ones(len(op),bool)
        l=m['lineage'][s];born=m['birth'][s];r=m['rad'][s]
        lin,c=np.unique(l,return_counts=True)
        conf=m['conf'][s];adam=m['adam'][s]
        count=lambda x:int(x.sum())
        exact=np.float32(torch.logit(torch.tensor(.01)).item())==m['logit'][s]
        attr=dict(**basic(op[s],r),seed=seed.get(k,sum(seed.values())),birth={str(i):count(born==i) for i in np.unique(born)},
          roots=len(lin),max_family=int(c.max()),mult5=count(c[c>=5]),sameSeed=count(exact),zeroAdam=count(adam==0),
          conf=dist(conf),eligible=count(conf>=.55),seedAbove5=count((born==0)&(op[s]>.05)),seedBelowCut=count((born==0)&(op[s]<1/255)))
        if prev:
            same=prev['logit'][s]==m['logit'][s]
            attr.update(unchanged=count(same),unchangedLow=count(same&(op[s]<1/255)),larger=count(r>prev['rad'][s]),shrunk=count(r<prev['rad'][s]),above_new=count((op[s]>.05)&(expit(prev['logit'][s])<=.05)))
        out[k]=attr
    return dict(count=len(op),next_uid=m['maxuid'],rejected=m['rejected'],actors=out,checkpoint=initial['stages'][str(n)]['checkpoint']),m
if __name__=='__main__':
    last=None
    for n in [2000,5000,10000,15000,20000,25000]:
        entry,last=calc(n,last)
        save(here/f'track_{n}.json',entry)
        print(n,entry['actors']['a17'],flush=True)
        gc.collect()
    om=omni();save(here/'track_omni.json',om)
    print(om['actors']['a17'])
