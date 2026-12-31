"""Side-by-side footprint and fixed-trajectory parent-decision statistics. CPU only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from refine_extract import *
from scipy.optimize import linear_sum_assignment
def key(x):return (x['actor'],x['camera'],x['raw'])
def stats(rows):
    n=len(rows)
    fields=('pixels','self_alpha','median','p90','area_median','broad','spatial','broad_subthreshold','effective_rows','effective_origins')
    return dict(n=n,mean={k:float(np.mean([v[k] for v in rows])) for k in fields},
                mean_relative_sigma=float(np.mean([v['median']/(2*np.sqrt(v['pixels'])) for v in rows])),
                effective_per_1000px=float(np.mean([v['effective_rows']/(4*v['pixels'])*1000 for v in rows])))
def summary(tag):
    doc=read(D/f'projection_{tag}.json')
    assert doc['source']==sha(HERE/'refine_projection.py')
    assert doc['checkpoint']==checkpoint(tag)[1]
    rows=doc['rows'];seen={key(x):x for x in rows};assert len(rows)==len(seen)==290
    A=[x for x in rows if x['group']=='left_only']
    B=[x for x in rows if x['group']=='left_paired']
    C=[seen[v['actor'],'CAM_FRONT',v['raw']] for v in B]
    assert len(A)==len(B)==len(C)==75
    shared=sorted({v['actor'] for v in A})
    def single(g,who):return [x for x in g if x['actor']==who]
    def equal(g):
        rec=[stats(single(g,actor)) for actor in shared]
        return {k:float(np.mean([x['mean'][k] for x in rec])) for k in rec[0]['mean']}
    def match(g,h):
        # One-to-one maximum-cardinality matching by actor and area, then minimum total log difference.
        a=np.log(np.array([v['pixels'] for v in g]))
        b=np.log(np.array([v['pixels'] for v in h]))
        d=abs(a[:,None]-b[None,:])
        ok=d<=np.log(1.1)
        x,y=linear_sum_assignment(np.where(ok,d,100.))
        return [(g[u],h[v]) for u,v in zip(x,y) if ok[u,v]]
    pairs=[]
    for who in shared:pairs.extend(match(single(A,who),single(B,who)))
    a,b=map(list,zip(*pairs))
    conf={k:stats(z) for k,z in [('left_only',A),('left_paired',B),('paired_front',C),('size_matched_left_only',a),('size_matched_left_paired',b)]}
    out=dict(groups=conf,shared4_equal=dict(left_only=equal(A),left_paired=equal(B)),
         area_matched=[(v['actor'],v['raw'],w['raw']) for v,w in pairs],
         by_actor={actor:{g:stats(single(arr,actor)) for g,arr in [('left_only',A),('left_paired',B),('paired_front',C)] if single(arr,actor)} for actor in sorted(set(x['actor'] for x in B))})
    # Same 5 front observations sampled uniformly over that actor's scored trajectory.
    allkeys=read(N/'cohort/keys.json')
    out['front_samples']={}
    for actor in sorted(set(x['actor'] for x in rows)):
        picks=[v for v in allkeys if v['actor']==actor and v['camera']=='CAM_FRONT']
        seq=[seen[key(picks[j])] for j in np.unique(np.linspace(0,len(picks)-1,5).astype(int))]
        out['front_samples'][actor]=dict(raw=[x['raw'] for x in seq],**stats(seq))
    ledger=read(D/'refine_ledger.json')[tag]
    assert ledger['checkpoint']==doc['checkpoint']
    for group,actors in [('all',list(ledger['actors'])),('shared4',shared)]:
        data=[ledger['actors'][a] for a in actors]
        counters={k:sum(x[k] for x in data) for k in ('clone_proposals','split_parents','low_only_qualified','final','initial','shared_origin_excess','distinct_origins','over_spatial_threshold_now','alive_split_children','alive_clones')}
        counters.update({k:sum(x['gradients'][k] for x in data) for k in ('qualified','gained','lost')})
        assert counters['qualified']==counters['split_parents']+counters['clone_proposals']
        assert counters['low_only_qualified']==counters['qualified']-counters['gained']+counters['lost']
        out[group]=counters
    out['projection_sha']=sha(D/f'projection_{tag}.json')
    return out
data=dict(S10=summary('S10'),G10=summary('G10'),ledger=sha(D/'refine_ledger.json'),scripts={str(p.name):sha(p) for p in sorted(HERE.glob('refine_*.py'))},
    convention=[
        'The two 10K fits share the same 672078 vehicle seeds. Ledger counts 16 actors. Left groups use the 14 matched actor cohort. All counts are parent-events or primitive rows as indicated.',
        'Each camera observation reports the alpha-contribution-weighted median and p90 major-axis standard deviation in 960px units, then an arithmetic mean across views. Area is pi times the projected standard deviations product. Pixels counts 480 labels. Alpha weighting includes self occlusion at one ray per label. Other actors and background are absent. Covariance uses +0.3 px^2 filter, EWA approximation, threshold 1/255 and actor camera-depth sort.',
        'Broad means projected sigma >4px, an audit diagnostic. Spatial means current longest sigma >0.01 scene units. Neither asserts a satisfied gradient at 10K. Effective rows = squared total weight / sum squared weights. Effective origins use per-seed summed weights. Descendants can diverge independently.',
        'Shared4 equal: mean of per-car means over groups containing all four. Area matched: same actor, mask sizes within factor 1.10, no reuse, no texture or pose match. Relative sigma divides by square root of 960 mask area.',
        'Counterfactual removes 960 gradient contributions at recorded decision windows, reuses full denominators and holds the trajectory fixed. It cannot predict subsequent training or rendering quality.'])
assert data['G10']['area_matched']==data['S10']['area_matched']
save(D/'refine_audit.json',data)
for k in ROOTS:
 print(k,data[k]['all'],data[k]['shared4'])
 for g,v in data[k]['groups'].items():print(g,v['n'],round(v['mean']['median'],3),round(v['mean']['broad_subthreshold'],5),round(v['mean_relative_sigma'],4))
 print('shared',data[k]['shared4_equal'])
print(budget())
