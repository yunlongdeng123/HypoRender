"""Read-only sparse full-scene compositing on the fixed 6,359 real shared rays."""
import inspect,sys,os,gc
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent/'s1_h35_20261227'
sys.path.insert(0,str(base/'coord/vehicle_depth'))
import replay as r
from replay import np,read,sha,W,J,b,output
from collections import defaultdict
# Reuse pinned camera transforms, frustum cull, tile cutoff, and depth order. Carry actor-relative indices.
def state(folder,step):
    src=inspect.getsource(r.restore)
    left="J/'scale_z'/str(step)/'eval/manifest.json'"
    assert src.count(left)==1
    env=dict(vars(r),MF=folder/'manifest.json')
    f=inspect.getsource(r.samples)
    target="np.full(tile.sum(),-1)"
    assert f.count(target)==1
    exec(src.replace(left,"MF")+'\n'+f.replace(target,'indices'),env)
    return env['restore'](step,1),env['samples']
def compute(label):
    folder={'A':J/'coord/trials/z1/eval','P05':W/here.name/'score/P05','Z25':J/'scale_z/25000/eval'}[label]
    if label=='A':
        sys.path.insert(0,str(base/'coord'))
        import readout_coord
        folder=readout_coord.OUT
    meta=read(folder/'manifest.json')
    assert meta['step']==(25000 if label=='Z25' else 5000)
    s,sample=state(folder,meta['step'])
    bank={};err=[];stats={};sums=defaultdict(list)
    for v in b.idx['rows']:
        if v['usable']<30:continue
        name=v['actor'];t=v['tag'];a=s['dyn'][t]
        mass=bank.setdefault(name,np.zeros(len(a['x'])))
        for j in (1,v['side']):
            f=v['name']+f'_{j}.npz'
            assert sha(r.R/'ref'/f)==b.rays[f] and sha(folder/'rays'/f)==meta['rays'][f]
            with np.load(r.R/'ref'/f) as ref,np.load(folder/'rays'/f) as snap:
                valid=ref['valid'];uv=ref['uv'][valid];known=snap['owner'][valid,0]
            ray,p,z,tags,idx=sample(s,uv,j,v['raw'])
            cuts=np.r_[0,np.bincount(ray,minlength=len(uv)).cumsum()]
            weight=np.zeros(len(ray))
            for i,h in zip(cuts,cuts[1:]):
                if i==h:continue
                tr=np.cumprod(1.-p[i:h]);n=int((tr>=1.e-4).sum())
                if n:weight[i:i+n]=p[i:i+n]*np.r_[1.,tr[:n-1]]
            sel=(tags==t)&(weight>0);k=idx[sel];w=weight[sel]
            alpha=np.bincount(ray[sel],w,minlength=len(uv))
            err.extend(abs(alpha-known))
            mass+=np.bincount(k,w,minlength=len(mass))
            count=np.bincount(ray[sel],minlength=len(uv))
            radius=a['size'][k]*100;op=a['op'][k]
            sums[name].append([len(uv),w.sum(),w[op<=.05].sum(),w[op<.005].sum(),w[abs(op-.01)<.001].sum(),w[radius>10].sum(),w@radius,len(w)])
            stats[v['name']+'_'+str(j)]=dict(n=len(uv),mean_alpha=float(alpha.mean()),touch=int((count>0).sum()),
                  p50_terms=float(np.median(count)),sum_w=float(w.sum()),w_above5=float(w[op>.05].sum()))
    cars={}
    for name,v in bank.items():
        n,w,sub5,half,near1,wide,sigma,terms=np.sum(sums[name],axis=0)
        assert abs(w-v.sum())<1.e-6 and w>0
        count=np.cumsum(np.sort(v)[::-1])
        cars[name]=dict(rays_both_views=int(n),owner=w/n,ever_nonzero=int((v>0).sum()),cover90=int(np.searchsorted(count,w*.90)+1),
           mass_above5=1-sub5/w,mass_belowHalf=half/w,mass_near1=near1/w,mass_over10cm=wide/w,weighted_cm=sigma/w,
           mean_terms=terms/n)
    diff=np.array(err)
    print(label,len(err),float(diff.max()),float(diff.mean()),cars['a17'],flush=True)
    assert len(err)==12718 and np.mean(diff)<.0002
    output(here/('contribution_'+label+'.json'),dict(label=label,source=sha(__file__),engine=sha(r.__file__),
        manifest=sha(folder/'manifest.json'),checkpoint=meta['checkpoint'],index=sha(b.REF),n=len(err),
        owner_error=[float(x) for x in (diff.mean(),np.quantile(diff,.99),diff.max())],actors=cars,units=stats))
if __name__=='__main__':compute(sys.argv[1])
