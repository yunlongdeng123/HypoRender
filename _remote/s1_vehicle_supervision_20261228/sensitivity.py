"""Sensitivity to time blocks. Descriptive, paired, no independent-laser assumption."""
import json,numpy as np
from pathlib import Path
from collections import Counter
B=Path(__file__).resolve().parent
arms=['A','F1','F2','S1','S2','S3']
def read(p):return json.loads(p.read_bytes())
def load(t):return read(B/'score/records'/(t+'.json'))
def run():
    batches={t:load(t) for t in arms}
    views={t:{q['name']:q for q in x['units'] if 'good' in q} for t,x in batches.items()}
    eligible=sorted(views['A'])
    assert len(eligible)==48 and all(sorted(q)==eligible for q in views.values())
    common=[name for name in eligible if all(q[name]['px'] is not None for q in views.values())]
    def mean(x):return float(np.mean(x)) if len(x) else None
    def mark(v):return dict(n=len(v),mean=mean(v),p95=np.percentile(v,95) if len(v) else None)
    scores={}
    for t in arms:
        q=views[t]
        rejected=Counter(k for row in q.values() if row['px'] is None for k in set(row['failure']['f']+row['failure']['r']))
        scores[t]=dict(shared=mark([q[k]['px'] for k in common]),failures=rejected,
          omit69_static=sum(v['static']['good'] for i,v in read(B/'score/time'/(t+'.json'))['road'].items() if i!='69'))
    base=views['A']
    def compare(x,y,skip=()):
        use=[k for k in eligible if base[k]['actor'] not in skip]
        first,second=views[x],views[y]
        for k in use:assert all(first[k][attr]==second[k][attr] for attr in ('usable','actor','raw','name','pair'))
        def sel(t):return np.asarray([views[t][k]['good'] for k in use])
        denom=np.array([base[k]['usable'] for k in use]);d=sel(y)-sel(x);rates=d/denom
        blocks=np.array([base[k]['raw']//10 for k in use])
        mat=np.array([[sum(d[blocks==v]),sum(denom[blocks==v]),sum(rates[blocks==v]),sum(blocks==v)] for v in np.unique(blocks)])
        all0=mat.sum(0);rng=np.random.default_rng(65)
        assert all0[1]==sum(denom) and (denom>=30).all()
        sim=mat[rng.integers(0,len(mat),(10000,len(mat)))].sum(1)
        lo,hi=np.percentile(sim[:,0]/sim[:,1]*100,[2.5,97.5])
        lr,hr=np.percentile(sim[:,2]/sim[:,3]*100,[2.5,97.5])
        leave=all0[None]-mat;gap=leave[:,0]/leave[:,1]*100
        return dict(blocks=len(mat),rays=int(sum(denom)),net=int(d.sum()),delta_pp=d.sum()/sum(denom)*100,interval_pp=[lo,hi],
          unit_delta_pp=mean(rates)*100,unit_interval_pp=[lr,hr],leave_block_out_pp=[float(gap.min()),float(gap.max())],
          cells=[int(f(d).sum()) for f in (lambda u:u>0,lambda u:u==0,lambda u:u<0)],
          per_actor={a:int(sum(k for k,z in zip(d,use) if base[z]['actor']==a)) for a in sorted({base[z]['actor'] for z in use})})
    pairs={}
    for t in arms[1:]:
        for a in {batches[t]['reference'],'A'}:
            pairs[a+'_'+t]=dict(all=compare(a,t),no_a3=compare(a,t,['a3']),no_a3_a17=compare(a,t,['a3','a17']),no_a19=compare(a,t,['a19']))
    return dict(shared_keys=common,order=arms,methods=scores,pairs=dict(sorted(pairs.items())),note='Pair by raw, actor and camera pair. Non-overlapping raw//10 blocks containing eligible observations, seed 65, 10000 resamples with replacement. Intervals are percentiles in percentage points. Cells count positive / tied / negative. A single scene and training realization. These intervals describe temporal sampling, not training variance or other scenes.')
if __name__=='__main__':
    r=run()
    (B/'sensitivity.json').write_text(json.dumps(r,indent=1,allow_nan=False)+'\n')
    print(r['methods'])
    for k,v in r['pairs'].items():
        print(k,v['all'])
