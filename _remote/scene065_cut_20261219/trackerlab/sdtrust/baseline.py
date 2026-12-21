"""Scene-065 P0-4. Pure CPU, common unedited ego controls and reusable rollout scoring.

Run from scene065_cut_20261219:
  uniad/venv/bin/python -B trackerlab/sdtrust/baseline.py
Call measure(path_or_rollout, sc=world.Scene()) from other CPU audits.
All thresholds are diagnostic. Log and future path values never feed a live policy.
"""
from pathlib import Path
import sys, math, json
import numpy as np

D = Path(__file__).resolve().parent
J = D.parents[1]
if str(J) not in sys.path:
    sys.path.insert(0,str(J))
import world as w

LIMITS = {
    "steer_right_deg": [.1], "yaw_vs_log_deg": [.5,1.,2.],
    "plan_right_1s_m": [.05], "plan_world_1s_m": [.1],
    "right_vs_log_m": [.05,.1,.25,.5,1.], "right_lane_m": [0.,.1,.25,.5,1.],
    "right_vs_log_lane_m": [.1,.5,1.], "corner_over_line_m": [0.],
    "center_over_line_m": [0.]
}

def _read_rows(rollout):
    if isinstance(rollout, (Path,str)):
        rollout = w.read(Path(rollout))
    return rollout["states"] if isinstance(rollout,dict) else rollout

def _ego(row):
    return np.asarray(row["actors"]["ego"] if "actors" in row else row["ego"],dtype=float)[:3]

def _rear(ego):
    return ego[:2] - w.ARM*w.unit(ego[2])

def _round(x):
    return round(float(x),6) if x is not None else None

def _measure(sc, row, i):
    e = _ego(row)
    ref = np.asarray(sc.log[i]["ego"])
    fr = w.unit(e[2])
    rt = np.array([fr[1], -fr[0]])
    right = sc.right
    a = row.get("applied")
    extent = np.array([u*fr*w.EGO[0]*.5+v*rt*w.EGO[1]*.5 for u in (-1,1) for v in (-1,1)])
    m = dict(speed_mps=row["speed"],right_vs_log_m=(e[:2]-ref[:2])@right,
             right_lane_m=sc.lane(e),right_vs_log_lane_m=sc.lane(e)-sc.lane(ref),
             yaw_vs_log_deg=math.degrees(w.wrap(ref[2]-e[2])),
             steer_right_deg=-math.degrees(a["steer"]) if a is not None else None,
             center_over_line_m=sc.lane(e,'46'),corner_over_line_m=max(sc.lane(p,'46') for p in extent+e[:2]))
    p = row.get("plan")
    if p is not None:
        p = np.asarray(p,dtype=float)
        if p.shape != (6,2) or not np.isfinite(p).all():
            raise ValueError("six [right,forward] points required")
        x,y = p[1]
        # Exact projection to the fixed map right axis used by Scene.lane.
        along = y*(fr@right)
        lateral = x*(rt@right)
        q = _rear(e)+y*fr+x*rt
        m.update(plan_right_1s_m=x,plan_forward_1s_m=y,plan_world_1s_m=along+lateral,
                 plan_heading_1s_m=along,plan_lateral_1s_m=lateral,
                 plan_lane_delta_1s_m=sc.lane(q)-sc.lane(_rear(e)))
    return dict(raw=i,**{k:(None if v is None else float(v)) for k,v in m.items()})

def _parts(sc,a,b,rows):
    # Exact decomposition of the excess lateral movement over an interval.
    # Both rear axle increments are expressed in each vehicle's own start frame.
    x,y = _ego(rows[a]),_ego(rows[b])
    l,r = map(np.asarray,(sc.log[a]['ego'],sc.log[b]['ego']))
    f,g = w.unit(x[2]),w.unit(l[2])
    right = sc.right
    dx,dl = _rear(y)-_rear(x),_rear(r)-_rear(l)
    heading = (dx@f)*((f-g)@right)
    distance = ((dx@f)-(dl@g))*(g@right)
    turn = (dx-(dx@f)*f-dl+(dl@g)*g)@right
    arm = w.ARM*((w.unit(y[2])-f-w.unit(r[2])+g)@right)
    diff = (y[:2]-x[:2]-r[:2]+l[:2])@right
    if abs(heading+distance+turn+arm-diff)>1e-8:
        raise ValueError("block reconstruction")
    return dict(start=a,end=b,delta_m=_round(diff),carried_heading_m=_round(heading),
                forward_diff_m=_round(distance),within_block_side_m=_round(turn),arm_m=_round(arm))

def measure(rollout, sc=None, name='replay'):
    """Score a complete raw000-based prefix. Does not import inference/renderer libraries."""
    if sc is None:
        sc=w.Scene()
    rows=_read_rows(rollout)
    if not (11<=len(rows)<=len(sc.log)) or not all(x.get('raw',i)==i for i,x in enumerate(rows)):
        raise ValueError("contiguous raw000..010 prefix required")
    if not (np.allclose(_ego(rows[10]),sc.log[10]['ego'],rtol=0,atol=1e-6) and
            abs(rows[10]['speed']-sc.motion(10)[0])<1e-6):
        raise ValueError("not the raw010 log handover")
    m = {i:_measure(sc,rows[i],i) for i in range(10,len(rows))}
    onset = {}
    for key,levels in LIMITS.items():
        for limit in levels:
            onset[key+'>'+str(limit)] = next((i for i,r in m.items()
                    if r.get(key) is not None and r[key]>limit),None)
    end=len(rows)-1
    stop=min(end,54)
    blocks=[_parts(sc,i,min(stop,i+5),rows) for i in range(10,stop,5)]
    totals={k:round(sum(z[k] for z in blocks),6) for k in
            ('delta_m','carried_heading_m','forward_diff_m','within_block_side_m','arm_m')}
    if abs(totals['delta_m']-m[stop]['right_vs_log_m'])>1e-5:
        raise ValueError("cumulative projection")
    def at(i):
        return {k:(_round(v) if k!='raw' else v) for k,v in m[i].items()}
    indices=sorted(set(range(10,stop+1,5))|{stop})
    first_10=next((i for i in m if i+2<=end and all(m[j]['right_vs_log_m']>.1 for j in range(i,i+3))),None)
    return dict(name=name,first=onset,summary=dict(end_raw=end,common_end=stop,common=at(stop),
                common_max_abs_vs_log_m=_round(max(abs(m[j]['right_vs_log_m']) for j in range(10,stop+1))),
                common_max_right_lane_m=_round(max(m[j]['right_lane_m'] for j in range(10,stop+1))),
                first_three_over_10cm=first_10,through_common=totals,final=at(end)),
                samples=[at(i) for i in indices],blocks=blocks)

def main():
    from trackerlab.bev065 import physics as p
    sc=w.Scene()
    fn=J/'work/sd_live_native/base/rollout.json'
    check=J/'trackerlab/bev065/final01/summary.json'
    previous=w.read(check)['cases']
    original=w.read(fn)
    assert original['policy']=='SparseDrive-S' and original['label']=='base'
    source=original['states']
    result={}
    for name,mode,end,old in [('log','log',198,'base_log'),('teacher','teacher',170,'base_teacher'),
                              ('idm',None,198,'base_follow'),('sd35','plan',len(source)-1,'base_plan')]:
        record=None if mode is None else p.driver(sc,source,mode,end)
        worlds,rows,hit,_=p.execute(sc,False,record=record,rear=0,limit=end)
        digest=w.obj_hash(worlds)
        assert digest==previous[old]['world_sha'] and hit==({k:previous[old]['hit'][k] for k in ('raw','fraction','pair')} if previous[old]['hit'] else None)
        if mode=='teacher':
            for i in range(10,end,5):
                e = _ego(rows[i])
                targets = np.array([sc.poses[j,:2,3]-_rear(e) for j in range(i+5,i+31,5)]) @ w.rot(e[2])
                rows[i]['plan']=np.column_stack((-targets[:,1],targets[:,0])).tolist()
        if mode=='plan':
            assert len(rows)==len(source)
            for i,r in enumerate(rows):
                q=source[i]
                assert r['ego']==q['actors']['ego'] and r['speed']==q['speed']
                assert w.obj_hash(worlds[i])==q['state'] and r['applied']==q.get('applied')
                if q.get('plan'):r['plan']=q['plan']
        rec=measure(rows,sc,name)
        if mode=='plan':
            assert rec==measure(fn,sc,name)
        result[name]=dict(rec,hit=hit,world_sha256=digest)
    pinned=[Path(__file__),J/'world.py',J/'run.py',Path(p.__file__),fn,check]
    out=dict(schema='scene065-sdtrust-p04-v1',cases=result,
       sources={str(x.relative_to(J)):w.h(x.read_bytes()) for x in pinned},
       track=w.TRACK,forwards=0,intervention='None. Every non-ego actor replays log. Initial state raw010.',
       methods={'log':'recorded poses, no plan','teacher':'oracle logged rear path with 2Hz Tracker',
                'idm':'causal ground-truth IDM and map lane at 10Hz, no learned plan',
                'sd35':'verified archived 35K native closed loop. No new inference.'},
       limits=LIMITS,
       definitions=[
           'First strict exceedance from raw010, measured before rounding at 10 Hz. Plans on 2 Hz ticks only. Null means unavailable or not exceeded.',
           'Positions are box centers. right_vs_log_m projects same-time center difference along the fixed Scene.right axis. right_lane_m subtracts interpolated lane 182 centerline at the actual longitudinal position.',
           'Right heading is reference yaw minus own yaw. Right steering negates the simulator steering. Center and corner use boundary 46. Positive means on the right side.',
           'Plans are relative to the rear axle. At 1 s, plan_world_1s_m equals forward projected by current heading plus local lateral projected to fixed map right. This is displacement, not lane position.',
           'Each half-second block splits excess center movement against the log into carried start heading, distance difference, residual lateral motion within block and rear-to-center rotation. Terms are kinematic, not causal.',
           'Common window raw010..054, last block four ticks. Teacher ends at raw170 for 3s future targets. All cases stop at relevant contact or specified end.'
       ])
    data=json.dumps(out,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    assert len(data)<150000
    path=D/'baseline.json'
    if path.exists():
        assert path.read_bytes()==data
    else:
        with path.open('xb') as f:f.write(data)
    print('verified',len(data),w.h(data))
    for k,r in result.items():print(k,r['first'],r['summary']['through_common'])
if __name__=='__main__':
    main()

