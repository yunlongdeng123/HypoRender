#!/root/autodl-tmp/envs/hyporender-cpu/bin/python -IB
"""Scene 065 matched LPIPS uncertainty. No model, rendering or training.

taskset -c 4 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB score_uncertainty.py --baselines
taskset -c 4 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB score_uncertainty.py
"""
import hashlib
import itertools
import json
import math
import os
import sys
from pathlib import Path
from functools import lru_cache

sys.path.insert(0,str(Path(__file__).resolve().parent))
import score_compare as compare
from score_photo import e,np,OUT,MASK,MASKS,CORE_FILE,CORE_SHA,SRC,MEASURES,resources,write

HERE=Path(__file__).resolve()
BASELINE=('F10','U10','Omni40')
SIZES=(10,5,20)
SEED=20261230
DRAWS=10000
TIMES=199
assert __debug__ and len(os.sched_getaffinity(0))==1 and not os.environ['CUDA_VISIBLE_DEVICES']
assert e.sha(SRC)=='be31fc4cbdfa191da0abce16d475b347d377d5c2c028a96a5d6902b6597d372f'
assert e.sha(compare.__file__)=='05a9c0062ff93108f9a85149fe71c3ee75d4776fab191a9847bb8ff6063870c0'

PROTOCOL=[
 'LPIPS Alex v0.1, first model minus second. Negative is better for the first model. Whole-image LPIPS is image weighted.',
 'Main observations have at least 128 valid pixels at 480x320 on a frozen physical identity. Average paired view deltas within each actor, then average the 15 actors equally. a18 is always reported separately.',
 'Target uses exclusive RGB support. Core also requires at least 8 pixels after 5x5 erosion. Target_on_core repeats target LPIPS on exactly those core-eligible crops.',
 'Raw indices 0 through 198 partitioned into disjoint consecutive blocks, starting at 0. The shorter final block stays intact. Draw as many blocks with replacement as observed, uniformly. All cameras, actors and paired models share multiplicities. Recompute both levels of means in each draw.',
 'The percentile interval uses the 2.5th and 97.5th percentiles. p_negative and p_positive are empirical fractions of valid draws. Per-actor draws require that actor. Equal-actor draws require all 15. Single-block support gets no interval. Jackknife ranges drop one complete block at a time.',
 'These are sensitivity estimates within one scene, conditional on visibility and the frozen labels. They do not measure variation across scenes, training runs or annotation errors.',
 'Each block contribution is the sum of its deltas divided by each actor total and the number of actors. They add to the paired mean. Gross loss share is its fraction of positive observation contributions, before negative contributions offset them. Worst cases are largest positive LPIPS deltas.'
]
def rounded(x):
    if x is None:return None
    assert math.isfinite(x)
    return round(float(x),10)
def check_metadata(doc,index):
    """Bind ordered support, including exact crop bounds and mask fingerprints."""
    h=hashlib.sha256()
    rows=iter(doc['objects'])
    current=next(rows,None)
    for key in e.ALL:
        h.update(index[key]['sha256'].encode())
        while current is not None and (current['raw'],current['camera'])==key:
            meta={k:v for k,v in current.items() if k not in MEASURES}
            h.update(json.dumps(meta,sort_keys=True).encode())
            assert len(meta['region_hash'])==64
            x,y,u,v=meta['xyxy']
            assert 0<=x<u<=960 and 0<=y<v<=640 and min(u-x,v-y)>=96
            assert meta['core_480']==0 or meta['core_480']>=8
            current=next(rows,None)
    assert current is None and h.hexdigest()==doc['support']
def inputs(tags):
    resources()
    assert e.sha(MASK/'manifest.json')==MASKS and e.sha(CORE_FILE)==CORE_SHA
    manifest=e.read(MASK/'manifest.json')
    index={(r['raw'],r['camera']):r for r in manifest['rows']}
    assert len(index)==len(manifest['rows'])==597 and set(index)==set(e.ALL)
    docs={};files={}
    for tag in tags:
        path=OUT/f'{tag}.json'
        data=path.read_bytes()
        doc=docs[tag]=json.loads(data)
        files[tag]=hashlib.sha256(data).hexdigest()
        assert doc['model']==tag
        compare.validate(doc,False)
        check_metadata(doc,index)
    assert len({x['evidence']['checkpoint'] for x in docs.values()})==len(tags)
    assert len({x['support'] for x in docs.values()})==1
    return docs,files

@lru_cache(None)
def multiplicities(width):
    count=(TIMES+width-1)//width
    rng=np.random.default_rng(np.random.SeedSequence([SEED,width]))
    weights=rng.multinomial(count,np.full(count,1./count),size=DRAWS).astype('d')
    assert np.all(weights.sum(1)==count)
    return weights

def interval(vals,loo,blocks):
    valid=vals[np.isfinite(vals)]
    leave=loo[np.isfinite(loo)]
    result=dict(blocks=int(blocks),draws=len(valid),loo_valid=len(leave))
    if blocks<2:return result
    assert len(valid)>0 and len(leave)>0
    result.update(p95=list(map(rounded,np.percentile(valid,[2.5,97.5]))),
           p_negative=rounded((valid<0).mean()),p_positive=rounded((valid>0).mean()),
           loo_range=[rounded(leave.min()),rounded(leave.max())])
    return result
def quot(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>0)
def bounds(i,width):
    return [int(i)*width,min((int(i)+1)*width,TIMES)-1]
def sample(deltas,times,groups,tags,width,inspect):
    """Joint multinomial non-overlapping block bootstrap with variable support sizes."""
    weights=multiplicities(width)
    blocks=len(weights[0])
    ids=times//width
    idx=(ids,groups)
    sums=np.zeros((blocks,len(tags)),float)
    counts=np.zeros_like(sums)
    np.add.at(sums,idx,deltas)
    np.add.at(counts,idx,1.)
    n=counts.sum(0)
    assert np.all(n>0)
    reps=quot(weights@sums,weights@counts)
    loo=quot(sums.sum(0)-sums,n-counts)
    present=np.count_nonzero(counts,axis=0)
    result=dict(equal=interval(reps.mean(1),loo.mean(1),np.count_nonzero(counts.sum(1))),
                by_actor={tag:interval(reps[:,k],loo[:,k],present[k]) for k,tag in enumerate(tags)})
    if inspect:
        contribution=deltas/n[groups]/len(tags)
        positive=np.maximum(contribution,0)
        share=np.bincount(ids,weights=positive,minlength=blocks)
        total=float(share.sum())
        if total:share/=total
        parts=(sums/n).mean(1)
        assert np.allclose(parts.sum(),(sums.sum(0)/n).mean(),atol=1e-12,rtol=0)
        ranked=np.argsort(-share,kind='stable')
        result['concentration']=dict(positive_mass=rounded(total),top3_share=rounded(share[ranked[:3]].sum()) if total else None,
            largest_loss_windows=[bounds(i,width) for i in ranked[:3] if share[i]>0])
        result['windows']=[]
        for k in range(blocks):
            b=int(np.argmax(sums[k]/n))
            result['windows'].append(dict(raw=bounds(k,width),observations=int(counts[k].sum()),
                actors=int(np.count_nonzero(counts[k])),delta_contribution=rounded(parts[k]),
                gross_loss_share=rounded(share[k]) if total else None,
                worst_actor=tags[b] if sums[k,b]>0 else None,
                worst_actor_contribution=rounded(sums[k,b]/n[b]/len(tags)) if sums[k,b]>0 else None))
        for j,tag in enumerate(tags):
            which=np.flatnonzero(counts[:,j])
            deg=which[sums[which,j]>0]
            result['by_actor'][tag]['worse_windows']=len(deg)
            if len(deg):
                k=deg[np.argmax(sums[deg,j])]
                result['by_actor'][tag]['worst_window']=dict(raw=bounds(k,width),n=int(counts[k,j]),
                       mean_delta=rounded(sums[k,j]/counts[k,j]),actor_delta_contribution=rounded(sums[k,j]/n[j]))
    return result
def case(pair,key):
    a,b=pair
    info={k:a[k] for k in ('raw','camera','actor','pixels_480','core_480','xyxy','region_hash') if k in a}
    info.update(first=rounded(a[key]),second=rounded(b[key]),delta=rounded(a[key]-b[key]))
    return info
def profile(pairs,key,tags,inspect=True):
    deltas=np.array([a[key]-b[key] for a,b in pairs],float)
    times=np.array([a['raw'] for a,b in pairs],int)
    groups=np.array([tags.index(a.get('actor','whole')) for a,b in pairs],int)
    assert set(groups)==set(range(len(tags))) and np.isfinite(deltas).all()
    by={}
    for j,tag in enumerate(tags):
        which=np.flatnonzero(groups==j)
        d=deltas[which]
        best=which[np.argmin(d)];worst=which[np.argmax(d)]
        by[tag]=dict(n=len(d),times=len(np.unique(times[which])),delta=rounded(d.mean()),
                 worse_views=int(np.count_nonzero(d>0)),better_views=int(np.count_nonzero(d<0)))
        if inspect and d.max()>0:by[tag]['worst_case']=case(pairs[worst],key)
        if inspect and d.min()<0:by[tag]['best_case']=case(pairs[best],key)
    equal=np.mean([deltas[groups==i].mean() for i in range(len(tags))])
    result=dict(n=len(pairs),equal_delta=rounded(equal),by_actor=by,
        worse_actors=sum(v['delta']>0 for v in by.values()),better_actors=sum(v['delta']<0 for v in by.values()))
    if inspect:
        order=np.argsort(-deltas,kind='stable')
        result['largest_losses']=[case(pairs[k],key) for k in order[:8] if deltas[k]>0]
    for width in SIZES:
        rec=sample(deltas,times,groups,tags,width,inspect and width==10)
        result[str(width)]=rec
    return result

def contrast(a,b):
    images,objects=compare.paired(a,b)
    tags=[v for v in a['actors'] if v!='a18']
    assert len(tags)==15
    pairs=list(zip(a['objects'],b['objects']))
    active=[p for p in pairs if p[0]['actor'] in tags and p[0]['pixels_480']>=128]
    core=[p for p in active if p[0]['core_480']>=8]
    assert len(active)>=len(core)>0
    for x,y in pairs:
        assert (x['core_lpips'] is None)==(x['core_480']<8)
        assert (y['core_lpips'] is None)==(y['core_480']<8)
    rare=[p for p in pairs if p[0]['actor']=='a18']
    assert rare
    result=dict(target=profile(active,'target_lpips',tags),core=profile(core,'core_lpips',tags),
        target_on_core=profile(core,'target_lpips',tags,False),
        whole=profile(list(zip(a['images'],b['images'])),'lpips',['whole'],False),
        a18=dict(n=len(rare),target=[case(p,'target_lpips') for p in rare],
            core=[case(p,'core_lpips') for p in rare if p[0]['core_480']>=8]))
    prior=compare.summarize(images,objects,a['actors'],True)['all_597']
    for r in ('target','core'):
        k=r+'_lpips'
        assert abs(prior['main']['equal_actors'][k]-result[r]['equal_delta'])<1.e-9
        for tag in tags:
            assert abs(prior['main']['by_actor'][tag][k]-result[r]['by_actor'][tag]['delta'])<1.e-9
    assert abs(result['whole']['equal_delta']-prior['whole']['lpips'])<1.e-9
    assert all(result['core']['by_actor'][t]['n']==result['target_on_core']['by_actor'][t]['n'] for t in tags)
    return result

def self_check():
    # Two cameras and two actors. One actor occurs in a single block. Missing
    # that actor must invalidate the equal mean without silently dropping it.
    times=np.array([0,0,2,9,10,198])
    groups=np.array([0,0,1,1,0,0])
    d=np.array([.3,-.1,-.2,-.1,.2,.6])
    proof=sample(d,times,groups,['a','b'],10,True)
    draws=multiplicities(10)
    valid=draws[:,0]>0
    assert proof['equal']['draws']==int(valid.sum())
    assert proof['equal']['loo_valid']==19
    assert 'p95' not in proof['by_actor']['b']
    numerator=.2*draws[:,0]+.2*draws[:,1]+.6*draws[:,19]
    denominator=2*draws[:,0]+draws[:,1]+draws[:,19]
    reference=(numerator[valid]/denominator[valid]-.15)/2
    np.testing.assert_allclose(np.percentile(reference,[2.5,97.5]),proof['equal']['p95'],rtol=0,atol=1.e-9)
    assert proof['windows'][-1]['raw']==[190,198] and proof['windows'][0]['observations']==4
    assert math.isclose(sum(w['delta_contribution'] for w in proof['windows']),.05,abs_tol=1e-9)
    assert math.isclose(sum(w['gross_loss_share'] for w in proof['windows']),1.,abs_tol=1e-9)

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--baselines',action='store_true')
    p.add_argument('--verify',action='store_true',help='Recompute and compare existing output with no writes')
    args=p.parse_args()
    self_check()
    tags=BASELINE if args.baselines else ('I10',)+BASELINE
    models,files=inputs(tags)
    contrasts={}
    for first,second in itertools.combinations(tags,2):
        name=first+'_minus_'+second
        d=contrasts[name]=contrast(models[first],models[second])
        print(name,[(k,d[k]['n'],d[k]['equal_delta'],d[k]['10']['equal'].get('p95')) for k in ('target','core')],flush=True)
    result=dict(schema='scene065.lpips-blocks.v1',status='PASS',script=e.sha(HERE),protocol=PROTOCOL,
        score_files=files,support=models[tags[0]]['support'],mask_manifest=MASKS,seed=SEED,
        draws=DRAWS,block_sizes=list(SIZES),numpy=np.__version__,
        weight_sha256={str(w):hashlib.sha256(multiplicities(w).astype('<i4').tobytes()).hexdigest() for w in SIZES},
        pairs=contrasts)
    path='uncertainty_baselines.json' if args.baselines else 'uncertainty.json'
    for tag,h in files.items():assert e.sha(OUT/f'{tag}.json')==h
    if args.verify:assert result==e.read(OUT/path)
    else:write(path,result)
    print('VERIFIED' if args.verify else 'PASS',path,e.sha(OUT/path),resources(),flush=True)

if __name__=='__main__':main()

