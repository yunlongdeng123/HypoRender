"""CPU-only offline controller checks for six saved SparseDrive rollouts.
Run with uniad/venv/bin/python -B trackerlab/gpu20/control_audit.py.
Only the simulator uses world labels. No new images or model calls.
"""
from pathlib import Path
import sys
import numpy as np
D=Path(__file__).resolve().parent
J=D.parents[1]
sys.path.insert(0,str(J))
import world as w
import run
CASES=['sd_live_native/L1','sd_live_native/base','sd2_clean_pair/L1',
       'sd2_recam_pair/L1','sd_straight_1/L1','sd_straight_1/base']
END=115

def filehash(p):
    return w.h(p.read_bytes())

def roster(sc,i,label,pose):
    actors=dict(sc.log[i],ego=pose)
    if label=='L1':
        actors['a17']=sc.cut[i].tolist()
    return actors

def sat_gap(sc,i,actors,other):
    return float(w.sat(*[np.array(actors[a]+sc.dims[i][a][:2]) for a in ['ego',other]]))

def replay(sc,label,rows=None,start=10,kind='actual'):
    """Substitute just the steering or just the longitudinal controller from start onward.
    Follow recorded steering through the last command. Hold that angle if extension needed.
    Never extend the recorded longitudinal actions beyond the logged end.
    """
    log=kind=='log'
    i0=0 if log else start
    end=END if kind in ('log','jerk_brake','instant_brake') else len(rows)-1
    if not log:
        pose,v=rows[start]['actors']['ego'],rows[start]['speed']
        acc=rows[start-1]['applied']['accel'] if start>10 else 0.
    prev=None
    first_stop=None
    min_gap=1e6
    for i in range(i0,end+1):
        if log:
            pose,v=sc.log[i]['ego'],sc.motion(i)[0]
        current=roster(sc,i,label,pose)
        hits=w.contacts(prev,current,sc.dims[i])
        min_gap=min(min_gap,sat_gap(sc,i,current,'a17'))
        if v<=1e-8 and first_stop is None:
            first_stop=i
        if kind=='actual':
            assert rows[i]['actors']['ego']==pose and rows[i]['speed']==v
            assert rows[i]['state']==w.obj_hash(current) and rows[i]['hits']==hits
        if hits or i==end:
            return dict(end_raw=i,hits=hits,speed_mps=v,first_stop=first_stop,
                        right_m=sc.lane(np.asarray(pose)),min_sat_a17_m=min_gap)
        prev=current
        if log:
            continue
        dt=sc.t[i+1]-sc.t[i]
        cmd=rows[min(i,len(rows)-2)]['applied']
        if kind=='jerk_brake':
            acc=max(-6.,acc-6.*dt)
        elif kind=='instant_brake':
            acc=-6.
        else:
            acc=cmd['accel']
        steer=0. if kind=='zero_steer' else cmd['steer']
        pose,v,_=w.advance(pose,v,acc,steer,dt)

def inspect(sc,name):
    folder=J/'work'/name
    settings=w.read(folder.parent/'settings.json')
    for code in ('world.py','run.py'):
        assert settings['codes'][code]==filehash(J/code)
    label=folder.name
    trace=w.read(folder/'rollout.json')
    assert trace['policy']=='SparseDrive-S' and trace['source']==w.TRACK
    rows=trace['states']
    actual=replay(sc,label,rows)
    assert trace['collision']==[actual['end_raw'],actual['hits']]
    assert actual['hits'][0][0:2].count('ego')==1
    target=next(k for k in actual['hits'][0][:2] if k!='ego')
    tracker=run.Tracker()
    controls=[]
    decisions=[]
    for i,r in enumerate(rows[:-1]):
        if 'plan' in r:
            tracker.set_plan(r['plan'],r['actors']['ego'],r['speed'])
        if i<10:
            continue
        check=tracker.command(r['actors']['ego'],r['speed'],sc.t[i]-sc.t[i-i%5],sc.t[i+1]-sc.t[i])
        if name.startswith('sd_straight'):
            check['requested_steer']=check['steer']
            tracker.steer=check['steer']=0.
        assert r['applied']==check
        controls.append(check)
        if 'plan' not in r:
            continue
        ego=r['actors']['ego']
        current=roster(sc,i,label,ego)
        a=current[target]
        c,s=abs(w.unit(ego[2]-a[2]))
        gap=float((np.array(a[:2])-ego[:2])@w.unit(ego[2])-.5*(w.EGO[0]+np.dot([c,s],sc.dims[i][target][:2])))
        decisions.append(dict(raw=i,speed_mps=r['speed'],right_m=r['ego_to_lane_m'],
            applied_mps2=check['accel'],steer_rad=check['steer'],target_gap_long_m=gap,
            target_sat_gap_m=sat_gap(sc,i,current,target),right_plan_1s_m=r['plan'][1][0]))
    assert [d['raw'] for d in decisions]==list(range(10,len(rows)-1,5))
    last=decisions[-1]['raw']
    sweep={i:replay(sc,label,rows,i,'jerk_brake') for i in range(10,last+1,5)}
    clear=[i for i,r in sweep.items() if not r['hits']]
    end=len(rows)-1
    log_right=sc.lane(np.asarray(sc.log[end]['ego']))
    return dict(rollout_sha256=filehash(folder/'rollout.json'),observed=actual,collision_partner=target,
                log_at_collision=dict(right_m=log_right,speed_mps=sc.motion(end)[0],
                relative_right_m=actual['right_m']-log_right),
                commands_verified=len(controls),accel_range_mps2=[f(x['accel'] for x in controls) for f in (min,max)],
                steer_range_rad=[f(x['steer'] for x in controls) for f in (min,max)],decisions=decisions,
                zero_steer_same_accel_to_original_end=replay(sc,label,rows,10,'zero_steer'),
                latest_clear_raw=max(clear,default=None),clear_raw=clear,
                last_decision_instant_brake=replay(sc,label,rows,last,'instant_brake'),brake_sweep=sweep)

def main():
    assert __debug__
    sc=w.Scene()
    results={name:inspect(sc,name) for name in CASES}
    receipt=dict(scope='CPU open-loop counterfactual, no rerendering or policy updates',
        endpoint='first world.contacts hit or raw115. zero_steer ends at original end or first hit.',
        trajectory='All other actors from world.Scene.log, except fixed cut for L1. Positive lane offset right, positive steer left.',
        sweep='Replace acceleration only at each possible decision tick until stop, 6 m/s^3 downward rate, lower limit -6 m/s^2. Last decision instant control bypasses jerk limit. Recorded steering, then last angle held.',
        clear_raw='No actor contact through raw115. Other actors replay logs even if ego slows.',
        sat='Minimum sampled separating-axis margin in metres. Contacts use full original swept test.',
        sources={x:filehash(J/x) for x in ('world.py','run.py')},track_sha256=w.TRACK,
        log_ego={a:replay(sc,a,kind='log') for a in ['base','L1']},runs=results)
    print(receipt['log_ego'])
    for k,s in results.items():
        print(k,'at end',s['observed'],'log',s['log_at_collision'],'last',s['decisions'][-1],
              'zero',s['zero_steer_same_accel_to_original_end'],'instant',s['last_decision_instant_brake'],
              'sweep',[(i,r['end_raw'],r['hits']) for i,r in s['brake_sweep'].items()])
    w.write(D/'control_audit.json',receipt)
if __name__=='__main__':
    main()

