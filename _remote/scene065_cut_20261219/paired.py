"""Falsifiable checks for the two causal links and an approximate physical contact time."""
from audit import *
def at_contact(seq):
    row=seq[-1]
    if not row['hits']:return None
    actor1,actor2,f=row['hits'][0]
    prev=seq[-2];dt=row['time_s']-prev['time_s']
    return dict(raw=row['raw'],pair=[actor1,actor2],first_hit_sample=f,
      time_s=prev['time_s']+dt*f,interval_s=[prev['time_s'],row['time_s']],sample_s=dt/20,
      endpoint_speed_mps=row['speed'])
def first_delta(rows,other,fn,tol):
    return next((i for i,(x,y) in enumerate(zip(rows,other)) if fn(x,y)>tol),None)
def evidence(root):
    path=ROOT/'work'/root
    rows={k.parent.name:read(k)['states'] for k in path.glob('*/rollout.json')}
    results={}
    for k,a in rows.items():
        init=a[10]; closing=[];valid=[]
        assert all(r['sensor'] and r['raw']==i for i,r in enumerate(a))
        assert all(r.get('replayed') for r in a[:81]) and len(a)>=81
        assert all(r['uniad']['pose_check']['max_error']<1.e-4 for r in a if 'uniad' in r)
        steps=[r for r in a if 'plan' in r]
        for r in steps:
            assert r['uniad']['pose_check']['history']==(r['raw']>0)
        results[k]=dict(hit=at_contact(a),replayed=sum('replayed' in r for r in a),decisions=len(steps),
            odometry_max_error=max(r['uniad']['pose_check']['max_error'] for r in steps),
            car_speed_mps={str(t):a[t]['speed'] for t in (10,15,20,30,40,60,80,95,97,105,115) if t<len(a)},
            first_plan_forward_m=init['plan'][0][1],straight_min_half_second_m=init['speed']*.5-.75,
            initial_track_request=init['control']['desired'],initial_control=init['applied']['accel'],
            final_gap_m=a[-1]['gap_m'],final_speed_mps=a[-1]['speed'])
    ref=rows['base'];edit=rows['L1']
    assert all(r['uniad']['bgr_sha256']==edit[i]['uniad']['bgr_sha256'] and r['plan']==edit[i]['plan'] for i,r in enumerate(ref[:11]) if 'plan' in r)
    out=dict(n=root,summary=results,contrast=compare(ref,edit))
    if 'L2_blind' in rows:
        A,B=rows['L2_blind'],rows['L2'];paired=list(zip(A,B))
        assert all(x['actors']['a17']==y['actors']['a17'] for x,y in paired)
        assert all(x['actors']['ego']==y['actors']['ego'] for x,y in zip(ref,rows['L1_replay']))
        assert all(x['actors']['a17']==y['actors']['a17'] for x,y in zip(edit,rows['L1_replay']))
        cause=compare(A,B)
        q=cause['first_token'];assert q is not None and all(x['state']==y['state'] for x,y in paired[:q+1])
        q0=first(paired,lambda a,b: 'uniad' in a and 'uniad' in b and a['uniad']['bgr_sha256']!=b['uniad']['bgr_sha256'])
        assert q0 is not None and q<q0 and A[q0]['actors']['ego']==B[q0]['actors']['ego']
        assert all(x['plan']==y['plan'] for x,y in paired[:q0] if 'plan' in x)
        assert A[q0]['actors']['a3']!=B[q0]['actors']['a3']
        out.update(history_intervention=dict(contrast=cause,a3_token_reference=decision(A[q])['token'],
           a3_token_actual=decision(B[q])['token'],first_model_rgb=q0,
           first_model_plan_max_change_m=float(np.linalg.norm(np.array(A[q0]['plan'])-B[q0]['plan'],axis=1).max()),
           first_applied_change=first(paired,lambda x,y:'applied' in x and 'applied' in y and any(abs(x['applied'][k]-y['applied'][k])>1e-5 for k in ['steer','accel'])),
           first_ego_change_1mm=first_delta(A,B,lambda x,y:xy(x,y,'ego'),.001)))
    return rows,out
if __name__=='__main__':
    a,r=evidence('native115')
    if len(sys.argv)>1:
        b,s=evidence('clean115')
        paired={k:compare(a[k],b[k]) for k in b}
        assert all(x['state']==y['state'] and x['sensor']['rgb']==y['sensor']['rgb'] for x,y in zip(a['base'],b['base']))
        assert len(a['base'])==len(b['base'])
        out=dict(native=r,clean=s,appearance=paired)
    else:out=dict(native=r)
    print(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False))
