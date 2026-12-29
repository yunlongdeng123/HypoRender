"""Same-support depth and registration, both across methods and across training ages."""
import os,sys
from pathlib import Path
import numpy as np
from factor import HERE,dirs,Capture,FIXED,prior,read,save,digest

def compare(paths):
    src=[read(p) for p in paths]
    names=list(src[0]['registration'])
    assert all(list(s['registration'])==names for s in src)
    inputs=[Capture(dirs[b],t,h) for s in src for b,t,h in zip(s['arms'],s['tags'],s['checkpoints'])]
    labels=[t for s in src for t in s['tags']]
    a=[prior.rays(FIXED[name],inputs) for name in names]
    reg=np.array([sum((s['registration'][nm]['px'] for s in src),[]) for nm in names],float)
    valid=np.isfinite(reg).all(1)
    assert len(a)==48 and valid.any()
    logic={}
    for g in ['all','LF','FR','a17','a3','a3_079','excluding_079','without_a19']:
        use=[i for i,nm in enumerate(names) if g=='all' or g in nm.split('_')[1:] or
             (g=='a3_079' and nm=='079_FR_a3') or (g=='excluding_079' and nm!='079_FR_a3') or
             (g=='without_a19' and not nm.endswith('_a19'))]
        def collect(k):return np.concatenate([a[i][k] for i in use],axis=0)
        ref=collect('ref')[:,:,None]
        both=np.isfinite(reg[use]).all(1)
        common=reg[use][both]
        row=dict(samples=len(ref),eligible=len(use),common_px=len(common),common_keys=[names[i] for i in use if valid[i]],
            mean=common.mean(0).tolist() if len(common) else None,p95=np.percentile(common,95,axis=0).tolist() if len(common) else None)
        for layer in ('','solo_'):
            z=collect(layer+'z')[:,:,0,:].astype(float)
            mask=(collect(layer+'alpha')[:,:,0,:]>=.5).all(1)
            err=z-ref
            good=mask&(np.abs(err)<=.15+.025*ref).all(1)
            ix=mask.all(1)
            assert ix.any() and np.isfinite(err[ix]).all()
            e=err[ix]
            row[layer+'depth']=dict(n=int(ix.sum()),covered=mask.sum(0).tolist(),good=good.sum(0).tolist(),
                mae_m=np.abs(e).mean((0,1)).tolist(),p90_m=np.percentile(np.abs(e),90,axis=(0,1)).tolist(),
                bias_m=e.mean((0,1)).tolist(),gap_m=np.abs(e[:,0]-e[:,1]).mean(0).tolist())
            if g in src[0]['groups']:
                assert row[layer+'depth']['good']==sum((s['groups'][g][layer+'good'] for s in src),[])
                assert row['samples']==src[0]['groups'][g]['rays']
        logic[g]=row
    assert logic['all']['samples']==6359 and logic['a3_079']['samples']==313
    assert logic['all']['samples']==logic['excluding_079']['samples']+313
    if len(src)==1:np.testing.assert_allclose(logic['all']['mean'],src[0]['metrics']['offset'])
    return dict(order=labels,groups=logic,inputs={p.name:digest(p) for p in paths},code=digest(Path(__file__)))
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
    n=int(sys.argv[1])
    assert n in (2,4)
    for steps in [[5],[10],[5,10]]:
        out=compare([HERE/f'compare_{s}_{n}.json' for s in steps])
        p=HERE/('depth_'+'_'.join(map(str,steps))+f'_{n}.json')
        if n==4:save(p,out)
        y=out['groups']['all']
        print(out['order'],y['common_px'],y['depth']['n'],y['depth']['mae_m'])
