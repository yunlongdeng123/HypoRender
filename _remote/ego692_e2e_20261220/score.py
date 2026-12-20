"""Score offline receding plans. No model code and no sensor feed-back."""
from pathlib import Path
import sys, math, json, hashlib, argparse
import numpy as np
from scipy.spatial.transform import Rotation
BASE=Path(__file__).resolve().parent
DATA=BASE.parent/'ego_ped_search_20261220'
sys.path.insert(0,str(DATA))
from screen_tracks import scene,ego,obj
from evaluate import poly,blend

PED='9tWcSOmR5vZDNsHHEMTrJA'
T=np.arange(301)/100.
KNOTS=np.arange(7)*.5
PHYS=dict(max_acceleration=3.,max_braking=6.,max_steer_rad=.45,wheelbase_m=2.8,
          plan_step_s=.5,check_step_s=.01,controller='local waypoint tracking, no replanning',readout_wait_s=.03)
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def rollout(velocity,cmd,delay=0):
    # 6 piecewise constant acceleration and road-wheel angle pairs. No reverse.
    reps=np.array([50-delay]+[50]*5)
    u=np.repeat(cmd.reshape(6,2),reps,axis=0)
    a,steer=np.vstack([np.zeros((delay,2)),u]).T
    # Clamp speed at each integration step, including restarts.
    z=np.minimum.accumulate(np.r_[0.,velocity+np.cumsum(a*.01)])[1:]
    v=np.r_[velocity,velocity+np.cumsum(a*.01)-z]
    ds=(v[:-1]+v[1:])*.005
    yaw=np.r_[0.,np.cumsum(ds*np.tan(steer)/PHYS['wheelbase_m'])]
    h=(yaw[1:]+yaw[:-1])*.5
    return np.column_stack([np.r_[0.,np.cumsum(ds*np.cos(h))],np.r_[0.,np.cumsum(ds*np.sin(h))],yaw,v])

def track(velocity,xy):
    bound=PHYS['max_steer_rad']
    delay=round(PHYS['readout_wait_s']*100)
    cmd=np.zeros((6,2))
    for i,point in enumerate(xy):
        idx=max(delay,i*50)
        x,y,h,v=rollout(velocity,cmd,delay)[idx]
        dt=((i+1)*50-idx)/100
        dx,dy=point-[x,y]
        forward=dx*math.cos(h)+dy*math.sin(h)
        left=dy*math.cos(h)-dx*math.sin(h)
        a=2*(forward-v*dt)/dt**2
        # Pure pursuit with a 2m look-ahead floor to limit near-stop jitter.
        delta=math.atan2(2*PHYS['wheelbase_m']*left,max(4.,dx*dx+dy*dy)) if forward>0 else 0.
        cmd[i]=[np.clip(a,-PHYS['max_braking'],PHYS['max_acceleration']),np.clip(delta,-bound,bound)]
    y=rollout(velocity,cmd,delay)
    return y,dict(a0=round(float(cmd[0,0]),4),speed1=round(float(y[100,3]),4),
        end_speed=round(float(y[-1,3]),4),control=np.round(cmd,4).tolist(),
        first_error=round(float(np.linalg.norm(y[50,:2]-xy[0])),4),
        tracking_error=round(float(np.linalg.norm(y[50::50,:2]-xy,axis=1).mean()),4),
        max_braking=round(float(max(0,-min(cmd[:,0]))),4))

def direct(xy):
    x,y=[np.interp(T,KNOTS,np.r_[0.,z]) for z in xy.T]
    # Smoothed waypoint tangent with initial heading fixed by measured pose.
    d=np.diff(np.vstack(([0.,0.],xy)),axis=0)
    angles=[0.]
    for v in d:
        angles.append(math.atan2(v[1],v[0]) if np.linalg.norm(v)>.15 else angles[-1])
    return np.column_stack([x,y,np.interp(T,KNOTS,np.unwrap(angles))])

def sample(raw,box,rows,times,poses):
    st=box['state']
    t0=times[raw]+box['age_s']['FRONT']
    assert abs(t0-(st['current_timestamp']-rows[0]['us']/1e6))<2e-6
    assert t0+3<times[-1]
    R=Rotation.from_euler('XYZ',st['ego_rot']).as_matrix()
    v=max(0.,float(R[:,0]@st['linear_velocity']))
    yaw=math.atan2(R[1,0],R[0,0])
    A=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
    logxy=(np.column_stack([np.interp(t0+T,times,col) for col in poses[:,:2].T])-st['ego_pos'][:2])@A
    assert np.linalg.norm(logxy[0])<.025
    logged=np.column_stack([logxy,np.interp(t0+T,times,poses[:,3])-yaw])
    ped=[]
    for when in t0+T:
        j=np.searchsorted(times,when,side='right')-1
        b=blend(rows[j]['objects'][PED]['box'],rows[j+1]['objects'][PED]['box'],(when-times[j])/(times[j+1]-times[j]))
        b[:2]=(np.array(b[:2])-st['ego_pos'][:2])@A
        b[3]-=yaw
        assert abs(b[2]-st['ego_pos'][2]-.9)<b[6]/2+.9
        ped.append(obj(b))
    def check(y):
        gaps=np.array([poly(ego([p[0],p[1],0,p[2]])).distance(poly(o)) for p,o in zip(y,ped)])
        return dict(min_gap=round(float(gaps.min()),4),contact_s=float(T[gaps==0][0]) if np.any(gaps==0) else None,
            end_x=round(float(y[-1,0]),4),end_y=round(float(y[-1,1]),4),
            closest_s=float(T[np.argmin(gaps)]),poses=np.round(y[::10,:3],4).tolist(),
            xy=np.round(y[::50,:2],4).tolist())
    return dict(raw=raw,decision_time_s=round(t0,6),v0=round(v,4),ped=np.round(ped[::50],4).tolist(),
                ped_10hz=np.round(ped[::10],4).tolist(),
                log=check(logged),coast=check(rollout(v,np.zeros(12)))),check,v,logxy[50::50]

def read(path):
    x=json.loads(path.read_bytes())
    a=x['anchor']
    ids=[s['raw'] for s in x['steps']]
    assert ids==([a-10,a-5,a] if a else list(range(40,121,5)))
    assert x['observations']=='v2_full_height' and x['frame']=='ego_forward_left'
    assert x['plan_dt']==.5 and x['seed']==692 and x['sampling_hz']==2
    assert x['adapter']==hashfile(BASE/x['model']/'adapter.py')
    # The first three CPU policies were also evaluated before registering SparseDrive.
    impl=(BASE/'policy.py').read_bytes()
    prior=hashlib.sha256(impl.replace(b",'sparsedrive')",b")")).hexdigest()
    assert x['script'] in (hashfile(BASE/'policy.py'),prior) and x['loader']==hashfile(BASE/'observation.py')
    for j,step in enumerate(x['steps']):
        p=BASE/'full'/('raw%03d.json'%step['raw'])
        assert hashfile(p)==step['packet'] and (j<2)==step['history']
        if j>=2:
            y=np.array(step['xy'])
            assert y.shape==(6,2) and np.isfinite(y).all()
            np.testing.assert_allclose(y,np.array(step['native'])-x['offset'],atol=1e-6)
    return x

def scores(trials):
    data,rows,poses,times,_=scene(DATA/'t692')
    clock=json.loads((BASE/'clocks.json').read_bytes())
    assert clock['source']==data['sha256'] and clock['frame_pose_equals_front']==len(rows)
    times=np.array(clock['front_s'])
    assert data['sha256']=='91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8'
    checks={}
    results=[]
    for path in trials:
        x=read(path)
        for step in x['steps'][2:]:
            raw=step['raw']
            if raw not in checks:
                box=json.loads((BASE/'full'/f'raw{raw:03d}.json').read_bytes())
                checks[raw]=sample(raw,box,rows,times,poses)
            context,check,v,gt=checks[raw]
            xy=np.array(step['xy'])
            y,fit=track(v,xy)
            dist=np.linalg.norm(xy-gt,axis=1)
            val=dict(raw=raw,device=x['device'],model=x['model'],blind=x['blind'],sequence=not x['anchor'],
                seconds=round(step['seconds'],3),source=path.name,sha=hashfile(path),
                plan=check(direct(xy)),bounded={**check(y),**fit},
                ade=round(float(dist.mean()),4),fde=round(float(dist[-1]),4),
                first_step_equivalent_accel=round(float(8*(xy[0,0]-.5*v)),3))
            results.append(val)
            print(x['model'],raw,val['plan']['end_x'],val['bounded']['min_gap'],val['bounded']['contact_s'],fit['a0'])
    return dict(protocol='Waymo692-2Hz-v2',physics=PHYS,samples=[checks[k][0] for k in sorted(checks)],results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('trials',nargs='+',type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(scores(a.trials),indent=2,allow_nan=False))
