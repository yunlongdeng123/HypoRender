"""Paired intervals from benchmark.py receipts. Printed JSON only.

nice -n 18 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB paired.py V25 U25
nice -n 18 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB paired.py U10 Q10
nice -n 18 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB paired.py Z25 Omni

Each command puts the trial first. Positive gain favors the trial.
"""
import argparse, hashlib, importlib.util, json, os, re
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
if os.nice(0)<18:
    os.nice(18-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
if not __debug__:
    raise RuntimeError('Python assertions required')
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'s1_vehicle_timing_20261229/staged/uncertainty.py'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(BASE)=='92dd8032d50f8ac379e2de45b4a6329cfb3348406ed78a06bc96d2f352acbb59'
spec=importlib.util.spec_from_file_location('time_blocks',BASE)
u=importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)

def load(tag):
    assert re.fullmatch('[UV](10|15|20|25)|Q10|Z25',tag)
    p=HERE/(tag+'.json')
    r=json.loads(p.read_bytes())
    assert r['status']=='PASS' and r['schema']==1 and r['script']==sha(HERE/'benchmark.py')
    assert r['order']==[tag,'OmniRe-noSMPL-40K'] and r['fitted_on_117_evaluation_views']==[False,True]
    assert r['evidence']['tag']==tag and r['evidence']['step']==1000*int(tag[1:])
    return r

def compare(a,b):
    x=load(a)
    omni=b=='Omni'
    y=x if omni else load(b)
    j=int(omni)
    assert a!=b and x['inputs']==y['inputs'] and x['protocol']==y['protocol']
    for k in ('step','views_sha','offsets','plan','ray_index','omni_checkpoint','native_views','rays'):
        assert x['evidence'][k]==y['evidence'][k], 'incompatible '+k
    def join(path,key,ids,metrics,n):
        left=x[path][key]
        right=y[path][key]
        assert len(left)==len(right)==n and len({tuple(r[k] for k in ids) for r in left})==n
        rows=[]
        for l,r in zip(left,right):
            z={k:l[k] for k in ids}
            assert all(l[k]==r[k] for k in ids) and z['raw'] in range(4,199,5)
            for k in metrics:
                assert l[k][1]==r[k][1]
                z[k]=[l[k][0],r[k][j]]
            z['block']=z['raw']//10
            rows.append(z)
        return rows
    whole=join('native','views',('raw','camera'),('psnr','ssim_y','lpips'),117)
    crops=join('native','vehicle_crops',('key','raw','actor'),('crop_lpips',),377)
    geom=join('geometry','rows',('name','raw','actor','n'),('px','covered','good'),48)
    actors=sorted({r['actor'] for r in crops})
    assert len(actors)==15
    groups=[[r for r in crops if r['actor']==a] for a in actors]
    w,rejected=u.weights(np.column_stack([u.block_totals(g,np.ones(len(g))) for g in groups]))
    stats={}
    def mean(rows,key,counts=False):
        d=np.array([r['n'] for r in rows]) if counts else np.ones(len(rows))
        num=u.block_totals(rows,np.array([r[key] for r in rows],float))
        den=w @ u.block_totals(rows,d)
        assert (den>0).all()
        return (w @ num)/den[:,None]
    def add(key,values,truth,lower=True,unit='LPIPS'):
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values[0],truth,rtol=0,atol=1e-9)
        delta=(values[:,0]-values[:,1])*(-1 if lower else 1)
        stats[key]=dict(unit=unit,lower_better=lower,values=values[0].tolist(),gain=delta[0],
                        ci95=np.percentile(delta[1:1+u.DRAWS],[2.5,97.5]).tolist(),
                        dirichlet95=np.percentile(delta[1+u.DRAWS:],[2.5,97.5]).tolist())
    order=[(x,0),(y,j)]
    for k,unit in [('psnr','dB'),('ssim_y','SSIM-Y'),('lpips','LPIPS')]:
        add(k,mean(whole,k),[z['native']['whole']['all'][k][i] for z,i in order],k=='lpips',unit)
    macro=np.mean([mean(g,'crop_lpips') for g in groups],axis=0)
    add('actor_equal_lpips',macro,[z['native']['actor_equal_lpips'][i] for z,i in order])
    add('observation_equal_lpips',mean(crops,'crop_lpips'),[z['native']['observation_equal_lpips'][i] for z,i in order])
    common=[r for r in geom if None not in r['px']]
    if len({r['block'] for r in common})>=5:
        add('common_offset',mean(common,'px'),np.mean([r['px'] for r in common],axis=0),True,'px')
    for k in ('le2','success','good','covered'):
        is_ray=k in ('good','covered')
        if not is_ray:
            for r in geom:
                r[k]=[p is not None and (k=='success' or p<=2.) for p in r['px']]
        add(k,100*mean(geom,k,is_ray),[100*z['geometry']['all'][k][i]/(6359 if is_ray else 48) for z,i in order],False,'pp')
    return dict(order=[a,b],receipts={tag:sha(HERE/(tag+'.json')) for tag in (a,b) if tag!='Omni'},
                checkpoints=[x['evidence']['checkpoint'],y['evidence']['omni_checkpoint' if omni else 'checkpoint']],
                scripts={p.name:sha(p) for p in (Path(__file__),BASE,HERE/'benchmark.py')},
                interpretation='Same-image fit reference only. Omni trained on these 117 views.' if omni else
                            'Matched same-step native S1 render comparison. No correction applied.',
                notes='Positive gain favors first. Rate values are percent and gain is percentage points. '
                      'Raw frame // 10 blocks sampled jointly, conditioned on all 15 cars. '
                      'Within-scene uncertainty only. No resampling of seeds or scenes. '
                      'Dirichlet is a sensitivity check. Common offset excludes failures. '
                      'No block intervals for sparse road probes.',
                seed=u.SEED,blocks=u.BLOCKS,draws=u.DRAWS,rejected=rejected,common=len(common),metrics=stats)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial')
    p.add_argument('reference')
    args=p.parse_args()
    print(json.dumps(compare(args.trial,args.reference),allow_nan=False))

