"""Report where the new term entered formal optimization and where it could not."""
from isolate import *
import numpy as np

def rows(job,stages):
    return [json.loads(s) for t in stages for s in (job/t/'steps.jsonl').read_text().splitlines()]
def count(r):
    side=r[0]['camera_name']!=CAMS[0]
    a=dict(samples=len(r),frames=len(set(v['raw'] for v in r)))
    assert all(('ray_loss' in v['stats'])==side for v in r)
    if side:
        for k in ('ray_active','ray_count','ray_a3','ray_alpha_sum','ray_loss','road_added_pixels'):
            arr=np.array([v['stats'][k] for v in r])
            assert np.isfinite(arr).all() and np.min(arr)>=0
            a[k]=dict(total=float(arr.sum()),mean=float(arr.mean()),max=float(arr.max()),nonzero=int((arr>0).sum()))
        a['weight_on_active']=a['ray_alpha_sum']['total']/max(1,a['ray_active']['total'])
    return a
def run(smoke=False):
    root,_=setup('road')
    ref=W/'s1_road_fov_20261225/road'
    stages=['test_R'] if smoke else ['formal_R','formal_SH']
    a=rows(ref/'job',stages)
    b=rows(root/'job',stages)
    assert all([v[k] for k in ('step','raw','camera_name','time_shift')]==[u[k] for k in ('step','raw','camera_name','time_shift')] for u,v in zip(a,b))
    first=next(i for i,v in enumerate(b) if v['stats'].get('ray_loss',0)>0)
    stats=dict(step=first+1,raw=b[first]['raw'],camera=b[first]['camera_name'],before=a[first]['loss'],
        after=b[first]['loss'],addition=b[first]['stats']['ray_loss'],
        prior_drift=max([abs(u['loss']-v['loss']) for u,v in zip(a[:first],b[:first])] or [0]))
    stats['difference']=stats['after']-stats['before']
    ranges=[(0,len(b))] if smoke else [(0,5000),(0,2000),(2000,3999),(3999,5000)]
    report={}
    for lo,hi in ranges:
        report[f'{lo+1}-{hi}']={c:count([v for v in b[lo:hi] if v['camera_name']==c]) for c in CAMS}
    print(stats)
    print([(k,q['samples'],round(q.get('weight_on_active',0),4)) for k,q in list(report.values())[0].items()])
    if not smoke:
        complete=read(root/'job/complete.json')
        base=read(ref/'job/complete.json')
        assert len(a)==len(b)==5000 and complete['draws']==base['draws']
        assert all(v['raw']%5!=4 and np.isfinite(v['loss']) for v in b)
        assert all(u['stats'].get('road_added_pixels')==v['stats'].get('road_added_pixels') for u,v in zip(a,b))
        save(A/'records/training.json',dict(first=stats,statistics=report,draws=base['draws'],
           base=base['sha256'],trial=complete['sha256'],training_only=True,source=sha(Path(__file__))))
if __name__=='__main__':run('--smoke' in sys.argv)
