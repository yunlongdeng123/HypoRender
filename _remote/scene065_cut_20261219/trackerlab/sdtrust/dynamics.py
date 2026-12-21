"""Pure CPU simulator audit. Command line from J: uniad/venv/bin/python -B trackerlab/sdtrust/dynamics.py."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
import math, json, struct, hashlib, sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
J=D.parents[1]
PB=J.parent/'streetworld_recam_20261212/eval/waymo_167'
sys.path[:0]=[str(J),str(PB)]
import world as w
from waymo_open_dataset import dataset_pb2 as pb
SOURCE=J.parent/'hugsim_alignment_20261206/data/physics'
def raw_data(sc):
    r=w.read(SOURCE/'receipt.json')
    h=hashlib.sha256()
    observations=[]
    with open(r['record'],'rb') as f:
        for i in range(199):
            buf=f.read(12)
            n=struct.unpack('<Q',buf[:8])[0]
            assert n==r['counts'][i]['crc']['payload_length']
            data=f.read(n);h.update(buf);h.update(data);h.update(f.read(4))
            frame=pb.Frame.FromString(data)
            E=np.array(frame.pose.transform).reshape(4,4)
            offset=frame.map_pose_offset
            origin=np.array([offset.x,offset.y,offset.z])
            E[:3,3]+=origin
            assert np.max(abs(sc.poses[i]-E))<1e-9
            if i==0:t0=frame.timestamp_micros
            assert abs((frame.timestamp_micros-t0)*1e-6-sc.t[i])<1e-8
            views=[]
            for c in sorted(frame.images,key=lambda z:z.name):
                assert c.HasField('velocity') and c.name==len(views)+1 and c.HasField('pose_timestamp')
                P=np.array(c.pose.transform).reshape(4,4)
                v=c.velocity
                views.append([c.pose_timestamp-t0*1e-6,P[0,3]+offset.x,P[1,3]+offset.y,
                              math.atan2(P[1,0],P[0,0]),v.v_x,v.v_y,v.w_z])
            assert len(views)==5
            observations.append(views)
        assert not f.read(1) and h.hexdigest()==r['record_sha256']
    return np.array(observations),h.hexdigest()

def rms(x):return float(np.sqrt(np.mean(np.square(x))))
def ma(x):return float(np.mean(np.abs(x)))
def stats(x):
    return dict(max_abs=float(np.max(np.abs(x))),mae=ma(x),rmse=rms(x),bias=float(np.mean(x)))
def q(x):
    return [float(z) for z in np.percentile(x,[5,50,95])]

def clock(sc,X):
    # Camera pose is ego pose at the camera pose timestamp. Empirically
    # estimate alignment from same-frame geometry, only first ten frames
    # for calibration. Frame.timestamp is not assumed to be pose time.
    v=X[:,:,4:6];sep=X[:,:,1:3]-sc.poses[:,None,:2,3]
    vv=np.sum(v*v,axis=2);moving=(vv>4).all(1)
    dt=np.sum(sep*v,axis=2)/np.maximum(vv,1e-6)
    timestamp=X[:,:,0]-sc.t[:,None]
    shift=timestamp-dt
    anchor=float(np.median(shift[:10]))
    cutoff=sc.t+anchor
    # Select last available measurement without using target poses.
    eligible=X[:,:,0]<=cutoff[:,None]
    assert np.all(eligible.any(1))
    src=np.argmax(np.where(eligible,X[:,:,0],-1e6),axis=1)
    assert set(src)=={1}
    left=X[np.arange(len(X)),src]
    axes=np.stack([np.cos(left[:,3]),np.sin(left[:,3])],-1)
    longitudinal=np.sum(axes*left[:,4:6],1)
    measured=np.maximum(longitudinal,0.)
    old=np.array([sc.motion(i)[0] for i in range(len(X))])
    timing=dict(
        schema_top=list(pb.Frame.DESCRIPTOR.fields_by_name),
        schema_camera=list(pb.CameraImage.DESCRIPTOR.fields_by_name),
        schema_velocity=list(pb.Velocity.DESCRIPTOR.fields_by_name),
        labels=['FRONT','FRONT_LEFT','FRONT_RIGHT','SIDE_LEFT','SIDE_RIGHT'],
        calibration_raw=[0,9],effective_frame_offset_ms=1000*anchor,
        inference='same-frame dot(camera_xy-frame_xy, camera_vxy) / norm(camera_vxy)^2 in moving samples',
        moving_min_speed_mps=2.,moving_n=int(moving.sum()),
        tag_offsets_ms_p05_med_p95=[q(z*1000) for z in timestamp[moving].T],
        relative_pose_offsets_ms_p05_med_p95=[q(z*1000) for z in dt[moving].T],
        offset_outliers_raw_5ms=np.flatnonzero(moving & (abs(shift[:,0]-anchor)>.005)).tolist(),
        source='FRONT_LEFT, most recent camera at or before calibrated pose time',
        sample_age_ms_p05_med_p95=q((cutoff-left[:,0])*1000),
        negative_longitudinal_samples=int(sum(longitudinal<0)),
        moving_proxy_speed_diff_mps=stats((old-measured)[moving]),
        origin='planar rear reference; frame and camera poses translated by the same map offset',
        examples=[])
    for j in [0,10,25,40,72,73,74,78,79,80,130]:
        timing['examples'].append(dict(raw=j,frame_backward_mps=old[j],front_speed_mps=np.sqrt(vv[j,0]),
            proxy_mps=measured[j],front_spacing_m=float(np.linalg.norm(sep[j,0])),
            tag_ms=timestamp[j,0]*1e3,pose_ms=dt[j,0]*1e3 if moving[j] else None))
    return timing,left,measured,old

def commands(t,v,rate):
    acc=np.zeros_like(v)
    acc[1:]=np.diff(v)/np.diff(t)
    angle=np.where(v>.5,np.arctan2(rate*w.WB,v),0.)
    return np.stack([np.clip(acc,-6,2.5),np.clip(angle,-.40,.40)],1)

def prior_controls(sc,left,speed,old):
    # Sensor proxy commands never use future frame poses. Use gyro rate
    # averaged over three samples on the past side only. No tuning on test.
    omega=np.array([left[max(0,i-2):i+1,6].mean() for i in range(len(left))])
    camera=commands(left[:,0],speed,omega)
    # A separate diagnostic based only on ego motions up to each step.
    rates=np.r_[0.,[sc.motion(i)[1] for i in range(1,len(old))]]
    poses=commands(sc.t,old,rates)
    return camera,poses

def step_scoring(sc,i,action,v0,period,phase=0,hold=False,reference='rear'):
    # Future Frame.pose only for scoring at +5,+10,+30. A held-command
    # trial uses a single pre-anchor input. A streamed replay receives
    # motion samples up to each step, without future pose targets.
    p=list(sc.log[i]['ego'])
    if reference=='wrong':p[:2]=sc.poses[i,:2,3].tolist()
    speed=v0
    out=[]
    for j in range(i,i+30):
        a,steer=action[(i if hold else j)-phase]
        p,speed,_=w.advance(p,speed,float(a),float(steer),period[j])
        if j-i+1 in [5,10,30]:
            target=sc.log[j+1]['ego']
            ef,el=(np.array(p[:2])-target[:2])@w.rot(target[2])
            yaw=math.degrees(w.wrap(p[2]-target[2]))
            out.append([math.hypot(ef,el),ef,el,yaw])
    return out

def summary(x):
    x=np.array(x)
    return dict(n=len(x),**{h:dict(fde_m=float(np.mean(y[:,0])),
                    p95_m=float(np.percentile(y[:,0],95)),max_m=float(np.max(y[:,0])),
                    long_mae_m=ma(y[:,1]),left_mae_m=ma(y[:,2]),yaw_mae_deg=ma(y[:,3]),
                    long_bias_m=float(np.mean(y[:,1])),left_bias_m=float(np.mean(y[:,2])))
                    for h,y in zip(['0.5s','1s','3s'],x.transpose(1,0,2))})

def speed_gate(sc,speed,old):
    path=J/'work/sd_live_native/base/rollout.json'
    rows=w.read(path)['states']
    first=float(np.linalg.norm(rows[10]['plan'][0]))
    cases={}
    for key,v in [('archive',old[10]),('camera_proxy',speed[10])]:
        a=0.;d=0.
        for j in range(10,15):
            dt=sc.t[j+1]-sc.t[j];a=max(-6.,a-6.*dt)
            d+=(v+.5*a*dt)*dt;v+=a*dt
        cases[key]=dict(straight_min_m=d,excess_m=d-first)
    return dict(first_plan_m=first,initial_deg=math.degrees(sc.log[10]['ego'][2]),
                world_long_mps=float(old[10]),camera_mps=float(speed[10]),
                half_second=cases)

def reference_checks(sc):
    # Exact dynamics replay from archived simulator actuator records;
    # these are simulated commands, distinct from real camera motion.
    check={}
    for mode in ('base','L1'):
        rows=w.read(J/'work/sd_live_native'/mode/'rollout.json')['states']
        p=rows[10]['actors']['ego'];v=rows[10]['speed']
        diffs=[]
        for i in range(10,len(rows)-1):
            a=rows[i]['applied']
            p,v,_=w.advance(p,v,a['accel'],a['steer'],sc.t[i+1]-sc.t[i])
            diffs.append(max(abs(v-rows[i+1]['speed']),max(abs(np.array(p)-rows[i+1]['actors']['ego']))))
        check[mode]=dict(steps=len(diffs),max_error=max(diffs))
    assert all(q['max_error']<1e-10 for q in check.values())
    return check

def main():
    assert __debug__
    sc=w.Scene()
    X,record_sha=raw_data(sc)
    timing,left,speed,old=clock(sc,X)
    sensor,poses=prior_controls(sc,left,speed,old)
    periods=np.diff(sc.t)
    starts=list(range(10,169,5))
    # Ten-frame clock calibration, then held-out targets. Whole windows
    # split in time with no overlap for the independent sensitivity table.
    independent=[10,40,70,100,130]
    low= [i for i in starts if i>=120]
    primary=[i for i in starts if i<=40]
    data={}
    modes=dict(
        stream=(sensor,speed,{}),
        stream_dt100=(sensor,speed,dict(period=np.full(len(periods),.1))),
        stream_old_v0=(sensor,old,{}),
        stream_old_pose=(poses,old,{}),
        stream_delay1=(sensor,speed,dict(phase=1)),
        stream_delay3=(sensor,speed,dict(phase=3)),
        stream_delay5=(sensor,speed,dict(phase=5)),
        forecast_hold=(sensor,speed,dict(hold=True)),
        forecast_hold_pose=(poses,old,dict(hold=True)),
        forecast_coast=(np.zeros_like(sensor),speed,dict(hold=True)),
        negative_wrong_origin=(sensor,speed,dict(reference='wrong')),
        negative_reverse_steer=(sensor*[1.,-1.],speed,{}),
    )
    for label,(actions,v,options) in modes.items():
        arr={}
        for i in starts:
            opts={'period':periods,**options}
            arr[i]=step_scoring(sc,i,actions,v[i],**opts)
        data[label]=dict(all=summary(list(arr.values())),early=summary([arr[i] for i in primary]),
                         disjoint=summary([arr[i] for i in independent]),low_speed=summary([arr[i] for i in low]),
                         samples={str(i):np.round(arr[i],6).tolist() for i in starts} if label in ('stream','forecast_hold','forecast_coast') else None)
    # A deliberately changed suffix must not alter a causal proxy prefix.
    for i in (10,25,40,75,100,130):
        y=left.copy();y[i+1:,:]=0.;y[i+1:,0]=left[i+1:,0]
        v=speed.copy();v[i+1:]=0.
        frozen,_=prior_controls(sc,y,v,old)
        assert np.array_equal(frozen[:i+1],sensor[:i+1])
    result=dict(
       schema='sdtrust-dynamics-v1',gpu=False,model_forwards=0,source_sha256=record_sha,frame_count=len(X),
       script_sha256=w.h(Path(__file__).read_bytes()),world_sha256=w.h((J/'world.py').read_bytes()),
       physics_sha256=w.TRACK,real_actuator_commands=False,
       observable='per-camera pose, linear and angular velocities plus logged frame poses; no throttle, brake or steering',
       protocol='stream uses past external velocity differences at every tick; forecast holds the pre-anchor command; no future pose in either inferred control',
       training_or_tuning='none; effective clock calibrated only at raw000-009',
       state='scene centers and headings; body x forward, y left. Integrator drives rear axle; wheelbase 2.8 m, center ahead 1.458 m',
       timing=timing,step_ms_p05_med_p95=q(periods*1000),
       controls='bounded backward speed derivative, trailing three gyro samples, steering disabled below 0.5m/s. Delay affects controls, not initial state.',
       speed_gate=speed_gate(sc,speed,old),simulated_command_replay=reference_checks(sc),
       sample_columns=['center_norm_m','signed_forward_m','signed_left_m','signed_yaw_deg'],
       starts=starts,early=primary,disjoint=independent,low_speed=low,prefix_invariance_checks=6,
       cases=data)
    payload=json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert len(payload.encode())<180000
    w.write(D/'dynamics.json',result)
    print('bytes',len(payload.encode()),'starts',starts,'sha',w.h((D/'dynamics.json').read_bytes()))
    print(result['speed_gate'],result['simulated_command_replay'])
    for name,y in data.items():
        print(name,*[k+':'+','.join(str(round(y[k][a]['fde_m'],4)) for a in ('0.5s','1s','3s')) for k in ('all','early','disjoint')])
if __name__=='__main__':main()

