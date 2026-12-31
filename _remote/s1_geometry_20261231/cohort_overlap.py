"""Sensitivity to qualification thresholds and matched area calipers. CPU only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cohort_score import *
from scipy.optimize import linear_sum_assignment
ROWS='87fbf726dd1aab7ed62236f5ecdbc291ce3e443af3e1e03cfac1ce01cc2b28c4'
SUMMARY='8b008e51c2c9c5e777780aad6b99bab5eb94c8638fa015f32873e987ca68b8d3'
def choose(hard,controls,ratio,limit):
    # Maximum cardinality then minimum total absolute log area difference.
    # Observations are unique in each arm. Never use predictions as matching costs.
    dist=np.full((len(hard),len(controls)),1e6)
    for i,x in enumerate(hard):
        for j,y in enumerate(controls):
            if x['actor']!=y['actor']:continue
            if limit is not None and abs(x['speed_mps']-y['speed_mps'])>limit:continue
            a,b=x['pixels_480'],y['pixels_480']
            if max(a,b)>ratio*min(a,b):continue
            dist[i,j]=abs(math.log(a/b))
    pi,pj=linear_sum_assignment(dist)
    pairs=[(hard[i],controls[j]) for i,j in zip(pi,pj) if dist[i,j]<1e6]
    if not pairs:return dict(n=0)
    x,y=map(list,zip(*pairs))
    assert len(set(map(key,x+y)))==2*len(x)
    def med(fn):return float(np.median([fn(a,b) for a,b in pairs]))
    tab=[]
    for a,b in pairs:
        tab.append([a['actor'],a['raw'],b['raw']])
    return dict(n=len(x),by_actor=Counter(r['actor'] for r in x),
        signed_raw_difference_p50=med(lambda a,b:a['raw']-b['raw']),
        larger_area_ratio_p50=med(lambda a,b:max(a['pixels_480'],b['pixels_480'])/min(a['pixels_480'],b['pixels_480'])),
        speed_diff_abs_mps_p50=med(lambda a,b:abs(a['speed_mps']-b['speed_mps'])),
        hard_later=sum(a['raw']>b['raw'] for a,b in pairs),
        hard_gap=diff_mean(x),paired_gap=diff_mean(y),difference=diff_mean(x)-diff_mean(y),
        higher_gap=sum(diff(a)>diff(b) for a,b in pairs),pairs=tab)
def publish(name,source,expected,verify):
    data=source.read_bytes()
    assert sha(data)==expected
    target=HERE/name
    assert target.resolve()==target and len(data)<100000
    if target.exists() or verify:assert target.read_bytes()==data
    else:
        with target.open('xb') as f:f.write(data)
    assert sha(target.read_bytes())==expected
    print(name,len(data),expected)
def main(verify):
    space()
    rows=get(OUT/'rows.json',ROWS)
    fast=[r for r in rows if r['fast']]
    hard=[r for r in fast if r['group']==HARD]
    controls=[r for r in fast if r['group']==PAIR]
    assert len(hard)==len(controls)==75
    caliper={str(ratio)+'_'+str(limit):choose(hard,controls,ratio,limit) for ratio in (1.10,1.25,1.50,2.0) for limit in (None,1.)}
    threshold={}
    for minimum in [1,32,64,96,128,192,256,512]:
        sub=[r for r in fast if r['camera']==L and r['front_pixels']<minimum]
        d=share(fast,sub)
        threshold[str(minimum)]={k:d[k] for k in ('hard','raw_fraction','G10')}
    result=dict(score_rows=ROWS,code=sha(Path(__file__).read_bytes()),
        definitions=['Threshold varies only the qualifying same-time front score. Frozen 555 denominator and required 128 pixels for each scored view remain unchanged.',
        'Match one-to-one, no reuse, same actor, left camera only. Ratio = larger / smaller physical mask area. Keys give maximum ratio and optional absolute speed difference in m/s. Maximize pair count then minimize absolute log area differences, without prediction information.',
        'Pairs are [actor, left_only raw, left_paired raw]. Gap is G10 target LPIPS minus Omni40. Positive difference indicates higher residual in supported left-only views. Temporal ordering and exposure conditions are not randomized.'],
        thresholds=threshold,caliper=caliper)
    h=save('overlap.json',result,verify)
    publish('cohort_summary.json',OUT/'summary.json',SUMMARY,verify)
    publish('cohort_overlap.json',OUT/'overlap.json',h,verify)
    for k,d in caliper.items():print(k,{a:b for a,b in d.items() if a!='pairs'})
    print('threshold',[(k,d['hard'],d['G10']['net_fraction']) for k,d in threshold.items()])
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--verify'])
    main('--verify' in sys.argv)
