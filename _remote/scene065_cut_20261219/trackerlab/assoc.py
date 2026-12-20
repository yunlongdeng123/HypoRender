"""Frozen 2 Hz replay. Tracking sees only xyxy, confidence. Evaluation runs after association."""
from pathlib import Path
import hashlib,json,sys,os,types
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'.algs'))
HASH={
'sort.py':'f5b10481ff9055b70f9e3f5d0126d5269ee91b16764a267a01f78ec3a2b931de',
'yolox/tracker/basetrack.py':'c938afcf7c516bba4a77155c2499fcae6f926df7a2faa6f73a4be1b073f9bb2d',
'yolox/tracker/byte_tracker.py':'7cecdcdd7998103969a4ba1772f4c9fb5560fd5eef05ca03e0d2df28346ca50b',
'yolox/tracker/kalman_filter.py':'9842d0dd9957c97e312d42e5789441add55082066d87cc051ac768143a46eb39',
'yolox/tracker/matching.py':'2f54bf0c183f577087391901562ae2bcd3c01633a3e077bd5d4168fafbd899a6'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
for path,expected in HASH.items():
    assert sha(D/'.algs'/path)==expected
np.float=float
# Remove display imports only. The Kalman filter, cost, assignment, aging and IDs remain upstream.
sort=types.ModuleType('sort')
src=(D/'.algs/sort.py').read_text().split('if __name__')[0]
src='\n'.join(row for row in src.splitlines() if not row.startswith(('import matplotlib','matplotlib.use','from skimage')))
exec(compile(src,'sort.py','exec'),sort.__dict__)
from yolox.tracker.byte_tracker import BYTETracker,BaseTrack

def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return w*h/max(1e-8,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)

def tracker(keys,method):
    BaseTrack._count=0
    sort.KalmanBoxTracker.count=0
    by=BYTETracker(types.SimpleNamespace(track_thresh=.30,track_buffer=30,match_thresh=.80,mot20=False),frame_rate=2)
    so=sort.Sort(max_age=2,min_hits=1,iou_threshold=.30)
    seq=[];prev={};nextid=1
    assert by.max_time_lost==2
    for row in keys:
        x=np.asarray(row['boxes'],dtype=np.float64).reshape(-1,5)
        assert np.isfinite(x).all() and np.all(x[:,4]>=.05)
        high=x[x[:,4]>=.30]
        if method=='iou':
            pairs=sorted((-iou(p,b),k,z) for k,p in prev.items() for z,b in enumerate(high))
            outputs={};used=set()
            for neg,k,z in pairs:
                if -neg>=.30 and k not in outputs and z not in used:
                    outputs[k]=high[z];used.add(z)
            for z,b in enumerate(high):
                if z not in used:outputs[nextid]=b;nextid+=1
            prev=outputs
        elif method=='sort':outputs={int(b[4]):b[:4] for b in so.update(high)}
        else:
            assert method in ('byte','byte_high')
            tracks=by.update(x if method=='byte' else high,(320,480),(320,480))
            outputs={int(t.track_id):[*t.tlbr,t.score] for t in tracks}
        seq.append({k:[float(v) for v in box] for k,box in outputs.items()})
    return seq

def report(seq,gt):
    data=[]
    for pred,r in zip(seq,gt):
        val,key=max([(iou(r['roi'],b),k) for k,b in pred.items()]+[(0,-1)])
        a=pred.get(key,[])
        data.append(dict(raw=r['raw'],iou=round(val,5),id=key if val>=.30 else None,
                         box=[round(x,2) for x in a[:4]] if val>=.30 else None,
                         score=round(a[4],5) if len(a)>4 and val>=.30 else None))
    def region(start,stop):
        sub=[r for r in data if start<=r['raw']<=stop]
        hits=[r for r in sub if r['id'] is not None]
        ids=[r['id'] for r in hits]
        return dict(ticks=len(sub),matches=len(ids),iou50=sum(r['iou']>=.5 for r in sub),
            mean_iou_on_hits=round(sum(r['iou'] for r in hits)/len(ids),5) if ids else None,
            misses=[r['raw'] for r in sub if r['id'] is None],adjacent_id_changes=sum(
            a['id']!=b['id'] for a,b in zip(sub,sub[1:]) if a['id'] and b['id']),
            segments=sum(b is not None and a!=b for a,b in zip([None]+[z['id'] for z in sub],[z['id'] for z in sub])),
            same_id=len(ids)==len(sub) and len(set(ids))==1,low_score_assists=[r['raw'] for r in hits if r['score'] and r['score']<.30])
    return dict(all=region(0,95),late=region(60,95),to75=region(60,75),frames=data)

def main():
    assert __debug__
    src=D/'detections.json';data=read(src); cases=data['cases']
    assert cases==read(D/'detections_v017.json')['cases'] and data['index_sha256']==sha(D/'inputs.json')
    methods=('iou','sort','byte','byte_high')
    answers={}
    for k,rows in cases.items():
        assert [r['raw'] for r in rows]==list(range(0,100,5))
        answers[k]={}
        for m in methods:
            ordered=tracker(rows,m)
            assert ordered[:16]==tracker(rows[:16],m) and ordered==tracker(rows,m)
            answers[k][m]=ordered
    # Artificial missed-confidence tick tests two-stage association without affecting the measured set.
    toy=[{'boxes':[[20,20,80,80,p]]} for p in [.9,.95,.18,.91]]
    assert len(tracker(toy,'byte')[2])==1 and not tracker(toy,'byte_high')[2]
    labels=D.parent/'trackwhy/audit.json'
    gt=read(labels)['cases']['diff115/L1']['steps']
    assert len(gt)==20 and all(r['roi'] for r in gt)
    res={k:{m:report(answers[k][m],gt) for m in methods} for k in cases}
    for k in res:
        print(k,[(m,v['all']['matches'],v['late']['matches'],v['late']['same_id'],v['late']['mean_iou_on_hits'],v['frames'][15]['id']) for m,v in res[k].items()])
    meta=dict(source=sha(src),gt=sha(labels),code=sha(Path(__file__)),vendor=HASH,dt=.5,ttl_ticks=2,
        byte_second_stage_verified=True,ordered_prefix_verified=True,replay_equal=True,threshold=.30,cases=res)
    (D/'assoc.json').write_text(json.dumps(meta,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':main()
