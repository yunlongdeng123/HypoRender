"""CPU audit. Run from the cut-in job, with uniad/venv/bin/python -B."""
from physics import (D,J,FOCUS,w,execute,baseline,driver,collisions,box_pair)
import numpy as np
import math, json, argparse
import plan_controller,verify_geom

def point(sc,p):
    f,l=((np.asarray(p[:2])-sc.log[0]['ego'][:2])@w.rot(sc.offset))
    return [round(float(f),3),round(float(-l),3),round(float(p[2]-sc.offset),5)]

def check_plan(sc,row,cut):
    i=row['raw']
    pose=row['actors']['ego']
    p=np.array(row['plan'])
    axes=np.array([[0,1],[-1,0]])
    d=np.vstack([[0.,0.],p@axes.T])@w.rot(pose[2]).T
    tangent=np.gradient(d,axis=0)
    yaw=np.arctan2(tangent[:,1],tangent[:,0]); yaw[0]=pose[2]
    def lift(frame):
        a=np.full_like(yaw,pose[2]) if frame=='fixed' else yaw
        ref=w.ARM-(.9437130093574524 if frame=='lever' else 0)
        return np.column_stack([np.asarray(pose[:2])+d+ref*(w.unit(a)-w.unit(pose[2])),a])
    def score(frame):
        target=lift(frame)
        if frame=='knots':idx=list(range(0,31,5))
        else:idx=list(range(31))
        # The archive is indexed at 10 Hz. A knot corresponds to the fifth frame.
        ego=np.column_stack([np.interp(idx,range(0,31,5),col) for col in target.T])
        size=[4.488,1.903] if frame=='compact' else w.EGO
        prev=None
        for offset,ego_pose in zip(idx,ego):
            j=i+offset
            a17=sc.cut[j] if cut else sc.log[j]['a17']
            old=prev if prev is not None and frame!='knots' else (None,None)
            s=box_pair(ego_pose,a17,size,sc.dims[j]['a17'],*old)
            if s is not None:return round((offset-1+s)*.1,6)
            prev=ego_pose,a17
        return None
    acc=0. if i==10 else row['_last_acc']
    v=row['speed'];dist=0.; instant=0.;v2=v
    for j in range(i,i+5):
        dt=sc.t[j+1]-sc.t[j]
        acc=max(-6.,acc-6.*dt)
        dist+=(v+.5*dt*acc)*dt;v+=acc*dt
        instant+=(v2-3.*dt)*dt;v2-=6.*dt
    assert min(v,v2)>0.
    span=float(np.linalg.norm(p[0]))
    return dict(raw=i,forward_m=round(p[0,1],4),right_m=round(p[0,0],4),
        min_straight_m=round(dist,4),instant_straight_m=round(instant,4),
        delta_straight_m=round(dist-span,4),path=[point(sc,pt) for pt in lift('physical')],
        contact_s={k:score(k) for k in ('physical','knots','lever','fixed','compact')})

def verify(sc,worlds,hit):
    result=verify_geom.audit(sc,worlds,FOCUS)
    a=result['first']
    if a or hit:
        assert a and hit and hit['raw']==a['raw'] and hit['pair']==a['pair'] and abs(a['fraction']-hit['fraction'])<2e-6,(a,hit)
    return result

def main(dst):
    assert __debug__
    sc=w.Scene()
    inputs={}
    def pin(path):
        inputs[str(path.relative_to(J))]=w.h(path.read_bytes())
    for name in ('physics.py','evaluate.py','verify_geom.py','plan_controller.py'):pin(D/name)
    for name in ('run.py','world.py','work/sd_live_native/settings.json','trackerlab/live/serve_sparse.py',
                 'trackerlab/sparsedrive/src/projects/mmdet3d_plugin/models/motion/decoder.py'):
        pin(J/name)
    prev={}
    for i,r in enumerate(sc.log):
        for ev in collisions(i,sc.log[i-1] if i else {},r,sc.dims[i],None):
            assert not set(ev['pair'])&FOCUS
            prev.setdefault('/'.join(ev['pair']),[]).append(i)
    bg={k:[v[0],v[-1],len(v)] for k,v in prev.items()}
    data=dict(scene='waymo-val-065',policy='SparseDrive-S',gpu_forwards=0,
        timeline='10 Hz world, 2 Hz archived plans, start raw010, first focal contact or stated end',
        interactions=sorted(FOCUS),background=bg,sha256=inputs,ilqr_sha=plan_controller.references(),
        physics_sha=w.TRACK,plans={},cases={},registered={})
    replay={'motion':{},'traces':{},'lanes':{},'dims':{}}
    for name in ('182','186','46'):
        replay['lanes'][name]=[point(sc,[*p,0])[:2] for p in sc.lanes[name][::3]]
    for a in sorted(FOCUS):
        replay['dims'][a]=[round(q,3) for q in next(m[a] for m in sc.dims if a in m)[:2]]
        replay['motion'][a]=[point(sc,r[a]) if a in r else None for r in sc.log]
    replay['motion']['cut']=[point(sc,p) for p in sc.cut]
    records={}
    for cut in (False,True):
        label='L1' if cut else 'base'
        root=J/'work/sd_live_native'/label
        for name in ('driver.json','rollout.json','audit.json'):pin(root/name)
        raw=w.read(root/'rollout.json')
        assert raw['policy']=='SparseDrive-S'
        rows=raw['states']
        assert [x['raw'] for x in rows if 'plan' in x]==list(range(0,51,5))
        for r in rows:
            if r['raw']>=10 and 'plan' in r:
                assert r['sparsedrive']['policy']=='SparseDrive-S'
                assert np.allclose(np.array(r['plan']),np.array(r['sparsedrive']['plan_streetworld'])-[0,.9437130093574524],atol=1e-6)
        data['plans'][label]=[check_plan(sc,dict(rows[i],_last_acc=rows[i-1]['applied']['accel'] if i>10 else 0),cut)
                              for i in range(10,51,5)]
        track=driver(sc,rows,'plan',55)
        for i,r in enumerate(rows):
            assert track[i]['ego']==r['actors']['ego'] and track[i]['speed']==r['speed']
            if 10<=i<len(rows)-1:assert track[i]['applied']==r['applied']
            assert w.obj_hash(dict(baseline(sc,i,cut),ego=track[i]['ego']))==r['state']
        data['registered'][label]=dict(states=len(rows),actions=len(rows)-11,exact=True,
            first=raw['collision'],jitter_ms=max(abs(sc.t[i+5]-sc.t[i]-.5)*1000 for i in range(10,51,5)))
        records[cut]=(rows,track)
    def add(tag,cut,trajectory=None,rear=0,delay=0,lag=5,detail=True,**kwargs):
        label='L1' if cut else 'base'
        key=label+'_'+tag
        assert key not in data['cases']
        worlds,states,hit,traffic=execute(sc,cut,trajectory,rear,delay,lag,**kwargs)
        oracle=verify(sc,worlds,hit)
        end=len(states)-1
        if hit:
            i=hit['raw']; f=hit['fraction']
            hit['time_s']=round(sc.t[i-1]*(1-f)+sc.t[i]*f,6)
            hit['ego_mps']=round(states[i-1]['speed']*(1-f)+states[i]['speed']*f,5)
        if tag=='plan':
            event=data['registered'][label]['first']
            assert event[0]==end and sorted(event[1][0][:2])==hit['pair']
            assert abs(event[1][0][2]-hit['fraction'])<.051
        def digest(seq):return w.obj_hash(seq)
        trace=states[-1]
        lane=np.array([sc.lane(r['ego']) for r in states])
        m=[sc.metrics(i,r) for i,r in enumerate(worlds)]
        jerk=[r['applied']['accel'] for r in states if r['applied']]
        summary=dict(end=end,hit=hit,min_a17_m=round(oracle['min_ego_a17_m'],5),min_at=oracle['min_ego_a17_at'],
            pair_steps=oracle['roster_pair_steps'],polygon=oracle['first'],end_mps=trace['speed'],right_end_m=lane[-1],
            right_peak_abs_m=np.max(abs(lane)),decel_min=min(jerk) if jerk else None,followers=traffic,
            lead17=next((i for i,r in enumerate(states) if (r['applied'] or {}).get('lead')=='a17'),None),
            world_sha=digest(worlds),ego_sha=digest(states))
        if tag.startswith('teacher'):
            delta=np.array([np.array(r['ego'][:2])-sc.log[i]['ego'][:2] for i,r in enumerate(states)])
            summary.update(max_center_error_m=np.max(np.linalg.norm(delta,axis=1)),max_side_error_m=np.max(abs(delta@sc.right)))
        data['cases'][key]=summary
        if detail:
            t=[]
            for i,r in enumerate(states):
                a=r['applied']
                t.append(point(sc,r['ego'])+[round(r['speed'],3),round(lane[i],3),round(m[i]['gap_m'],3),
                    round(a['accel'],3) if a else None])
            tracks={'ego':t}
            for who in traffic:tracks[who]=[point(sc,st[who]) if who in st else None for st in worlds]
            replay['traces'][key]=tracks
        print(key,end,hit['pair'] if hit else '-',round(summary['min_a17_m'],3), round(lane[-1],3),flush=True)
        return states,worlds
    for cut in (False,True):
        label='L1' if cut else 'base'
        rows,track=records[cut]
        for mode,end in [('log',198),('teacher',170),('teacher_local',170),('no_lateral',55)]:
            add(mode,cut,driver(sc,rows,mode,end))
        add('plan',cut,track)
        add('cross',cut,records[not cut][1])
        for k in ('local','world'):add('ilqr_'+k,cut,plan_controller.simulate(sc,rows,k))
        log,_=add('follow',cut)
        single,single_world=add('rear1',cut,rear=1)
        joint,joint_world=add('rear2',cut,rear=2)
        assert log[:-1]==joint[:len(log)-1] and single[:-1]==joint[:len(single)-1]
        assert all(q['ego']==r['ego'] for q,r in zip(log,joint))
        assert all(q.get('a0')==r.get('a0') for q,r in zip(single_world,joint_world))
        for i in range(10,51,5):
            for cadence in (1,5):
                add('at%d_%d'%(i,cadence),cut,rear=2,prefix=track,takeover=i,cadence=cadence,
                    detail=(cadence==5 and i in (25,30,35,40,45,50)))
        assert data['cases'][label+'_at10_1']['world_sha']==data['cases'][label+'_rear2']['world_sha']
        for takeover in (10,25,40,45):
            for axis in ('long','lat'):
                add(axis+str(takeover),cut,prefix=track,takeover=takeover,cadence=5,axis=axis,
                    limit=len(rows)-1,detail=(takeover==10))
        for delay in (3,5,8,10):add('delay'+str(delay),cut,rear=2,delay=delay,detail=False)
        for lag in (0,8,10):add('lag'+str(lag),cut,rear=2,lag=lag,detail=False)
    data['replay_sha']=w.obj_hash(replay)
    assert len(data['cases'])==88
    dst.mkdir(exist_ok=True,parents=True)
    w.write(dst/'summary.json',data)
    w.write(dst/'replay.json',replay)
    print('VERIFIED',len(data['cases']),w.obj_hash(data),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('out',type=type(J))
    main(a.parse_args().out)
