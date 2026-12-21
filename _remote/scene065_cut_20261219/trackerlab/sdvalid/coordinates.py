"""CPU-only SparseDrive adapter audit: coordinate, time, speed and label checks.
Run from scene065_cut_20261219 with uniad/venv/bin/python -B trackerlab/sdvalid/coordinates.py.
No inference. No original sensor pixels or checkpoint parameters are loaded.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import json
import sys
import math
from pathlib import Path
import ast
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
J=D.parents[1]
S=D.parent/'sparsedrive'
SRC=S/'src'
MODEL=SRC/'projects/mmdet3d_plugin/models'
sys.path[:0]=[str(S),str(J)]
import parser_vendor as parser
import world as w
import run

F=parser.FIXED_LIDAR_TOP_TO_EGO.astype(float)
U=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]) # front/left -> right/front
A=U@F[:3,:3]
BIAS=(U@F[:3,3])[:2]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def maxabs(x):return float(np.max(np.abs(x)))
def mm(x):return [float(np.min(x)),float(np.max(x))]
def dist(x):return np.linalg.norm(x,axis=-1)

def pin_sources():
    files=[
        D/'coordinates.py',J/'world.py',J/'run.py',J/'uniad/rear.json',
        D.parent/'diag/real_data/pairs.json',D.parent/'live/serve_sparse.py',
        D.parent/'diag/runtime.py', S/'parser_vendor.py', S/'adapter.py',
        SRC/'tools/data_converter/nuscenes_converter.py',SRC/'projects/configs/sparsedrive_small_stage2.py',
        MODEL/'instance_bank.py',MODEL/'motion/instance_queue.py',
        MODEL/'motion/motion_planning_head.py',MODEL/'motion/decoder.py',
        MODEL/'detection3d/detection3d_blocks.py',
        *[J/'work/sd_live_native'/arm/'rollout.json' for arm in ('base','L1')]]
    settings=w.read(J/'work/sd_live_native/settings.json')['codes']
    for key in ('world.py','run.py','trackerlab/live/serve_sparse.py','trackerlab/sparsedrive/adapter.py',
                'trackerlab/sparsedrive/parser_vendor.py'):
        assert settings[key]==sha(J/key)
    assert tuple(parser.CAMERA_ORDER)==('FRONT','FRONT_RIGHT','FRONT_LEFT','BACK','BACK_LEFT','BACK_RIGHT')
    assert np.array_equal(parser._command_one_hot(2),[0,0,1])
    # pin implementation details on which the conversions below depend
    training=(SRC/'tools/data_converter/nuscenes_converter.py').read_text()
    assert all(s in training for s in ('pose_mat = get_global_sensor_pose(sample_cur, nusc)',
        'ego_fut_trajs[1:] - ego_fut_trajs[:-1]', 'ego_status.extend(pose_data["vel"])',
        'command = np.array([0, 0, 1])  # Go Straight'))
    assert 'cumsum(dim=-2)' in (MODEL/'motion/decoder.py').read_text()
    head=MODEL/'motion/motion_planning_head.py'
    methods=[node.name for node in ast.walk(ast.parse(head.read_text())) if isinstance(node,ast.FunctionDef)
             and any(isinstance(v,ast.Constant) and v.value=='ego_status' for v in ast.walk(node))]
    assert len(methods)==1 and 'loss' in methods[0]
    assert 'cache_planning(instance_feature[:, num_anchor:], plan_status)' in head.read_text()
    assert 'ego_anchor[..., VY] = prev_ego_status[..., 6]' in (MODEL/'motion/instance_queue.py').read_text()
    assert 'queue_length = 4' in (SRC/'projects/configs/sparsedrive_small_stage2.py').read_text()
    return {p.relative_to(J).as_posix():sha(p) for p in files},methods

def pose_and_status(T,speed,rate):
    info=dict(ego_rot=Rotation.from_matrix(T[:3,:3]).as_euler('XYZ'),ego_pos=T[:3,3],
              linear_velocity=T[:3,0]*speed,angular_velocity=[0.,0.,rate],accelerate=np.zeros(3),ego_steer=0.)
    status=parser._ego_status(info)
    assert status.shape==(10,)
    assert maxabs(status[[0,1,2,3,4,9]])==0.
    return parser._ego_to_global(info)@parser.FIXED_LIDAR_TOP_TO_EGO, maxabs(status[5:9]-[rate,speed,0,0])

def clocks_and_rays(sc,rows):
    # Use native parser math for all actual camera matrices. Validate via
    # independent world rays in each physical camera's own optical frame.
    stamps=[];rays=[];delays={k:[] for k in parser.CAMERA_ORDER[:3]};camera_shift=[]
    timing=[];speed_errors=[];pose_errors=[];samples=0
    from_real=w.read(J/'uniad/rear.json')['rear']
    base=np.array(rows[0]['T_map_ego'])
    prior=None
    for r in rows:
        E=np.array(r['T_map_ego'])
        i=r['raw'];assert maxabs(E-sc.poses[i])<1e-8
        dt=(r['timestamp_us']-rows[0]['timestamp_us'])*1e-6
        assert abs(dt-(sc.t[i]-sc.t[rows[0]['raw']]))<1.e-9
        stamps.append(float(np.float32(dt)))
        Ts,err=pose_and_status(np.linalg.solve(base,E),r['speed'],r['yaw_rate'])
        speed_errors.append(err)
        if prior is not None:
            old,X=prior
            transform=np.linalg.inv(Ts)@X
            expected=np.linalg.solve(E@F,old@F)
            pose_errors.append(maxabs(transform-expected))
        prior=(E,Ts)
        params={}
        resize=np.diag([1600/480,900/320,1.])
        resize[:2,2]=.5*(np.diag(resize)[:2]-1)
        for name in parser.CAMERA_ORDER[:3]:
            v=r['rig'][name.lower()]
            cam=np.array(v['T_map_camera'])
            params[name]=dict(ego2camera=np.linalg.solve(cam,E),K=resize@v['K'])
            delay=v['exposure_s']-r['timestamp_us']*1e-6
            delays[name].append(1000*delay)
            if name=='FRONT':
                camera_shift.append(r['speed']*delay)
        for key,cam in from_real.items():
            p=cam['intrinsic']
            K=[[800/math.tan(p['fovx']/2),0,2*p['cx']],[0,450/math.tan(p['fovy']/2),2*p['cy']],[0,0,1]]
            params[key[4:]]=dict(K=K,ego2camera=np.asarray(cam['l2c'])@np.linalg.inv(F))
        projection=parser._projection_mat_from_sim_cameras(dict(cam_params=params))
        assert projection.shape==(6,4,4)
        for idx,name in enumerate(parser.CAMERA_ORDER[:3]):
            v=r['rig'][name.lower()]
            for u,t,z in ((12.,130.,5.),(240.,160.,15.),(468.,312.,30.)):
                q=np.linalg.solve(v['K'],[u,t,1])*z
                world=np.asarray(v['T_map_camera'])@np.r_[q,1.]
                predicted=projection[idx]@np.linalg.solve(E@F,world)
                gold=[((u+.5)*1600/480-.5)*.44,((t+.5)*900/320-.5)*.44-140]
                rays.append(maxabs(predicted[:2]/predicted[2]-gold))
                samples+=1
    timing=np.diff(stamps)
    assert maxabs(rays)<.001 and maxabs(speed_errors)<1e-5 and maxabs(pose_errors)<1e-4 and maxabs(timing-.5)<.001
    return dict(frames=len(rows),dt_s_range=mm(timing),status_max_error=maxabs(speed_errors),
                max_prev_transform_error=maxabs(pose_errors),front_ray_samples=samples,
                max_native_projection_error_px=maxabs(rays),camera_delay_ms={k:mm(v) for k,v in delays.items()},
                front_speed_times_delay_m=mm(camera_shift),front_raw10_or_14_m=camera_shift[2],
                raw10_or_14=rows[2]['raw'])

def labels(sc,rows):
    # Reproduce converter targets on this scene: world positions of the
    # virtual sensor expressed in the current sensor axes, then differences.
    half=[];full=[];command=[]
    for r in rows:
        i=r['raw']
        poses=sc.poses[i:i+31:5]
        virtual=poses@F
        pts=(virtual[:,:3,3]-virtual[0,:3,3])@virtual[0,:3,:3]
        label=np.diff(pts,axis=0)[:,:2].astype(np.float32)
        decoded=label.cumsum(0).astype(float)
        relative=decoded@A[:2,:2].T
        target=((poses[1:,:3,3]-poses[0,:3,3])@poses[0,:3,:3]@U.T)[:,:2]
        # Isolate the sensor arm movement and 2-D truncation.
        arm=(virtual[1:,:3,3]-poses[1:,:3,3])-(virtual[0,:3,3]-poses[0,:3,3])
        arm=(arm@poses[0,:3,:3]@U.T)[:,:2]
        delta=relative-target
        command.append(abs(pts[-1,0])<2.)
        exact=pts[1:]@np.linalg.inv(virtual[0,:3,:3])@poses[0,:3,:3]@U.T
        assert maxabs(exact[:,:2]-arm-target)<1e-8
        for key,sel in ((half,slice(0,1)),(full,slice(None))):
            key.extend(np.stack([dist(delta),abs(delta[:,0]),abs(delta[:,1]),dist(arm),dist(delta-arm)],-1)[sel])
    return dict(straight_targets=int(sum(command)),sequences=len(command),
                fields=['total_norm_m','right_abs_m','forward_abs_m','sensor_arm_norm_m','projection_residual_norm_m'],
                max_first_knot=np.max(half,0).tolist(),max_all_knots=np.max(full,0).tolist())

def play(sc,rows,kind,cut):
    # Frozen relative displacements, same tracker. For the lever estimate
    # derive yaw only from predicted path tangents, never from future truth.
    tr=run.Tracker()
    prev=None;peak=0.;pose=rows[10]['actors']['ego'];v=rows[10]['speed'];hit=[]
    for i in range(10,56):
        actors=dict(sc.log[i],ego=pose)
        if cut:actors['a17']=sc.cut[i].tolist()
        hit=w.contacts(prev,actors,sc.dims[i])
        if kind=='archive':
            assert pose==rows[i]['actors']['ego'] and v==rows[i]['speed'] and hit==rows[i]['hits']
        if i==55 or hit:break
        if i%5==0:
            p=np.asarray(rows[i]['plan'])
            if kind=='lever_tangent':
                x=np.vstack(([0.,0.],p))
                tangent=np.gradient(x,axis=0)[1:]
                forward=tangent/dist(tangent)[:,None]
                arm=BIAS[1]*(forward-[0.,1.])
                peak=max(peak,float(dist(arm).max()))
                p=p-arm
            if kind=='planar_inverse':
                # Assume zero vertical motion in ego frame and solve for
                # virtual sensor 2-D displacements, matching a planar scene.
                p=np.array(rows[i]['sparsedrive']['plan_native'])@np.linalg.inv(A[:2,:2])
            tr.set_plan(p.tolist(),pose,v)
        dt=sc.t[i+1]-sc.t[i]
        action=tr.command(pose,v,sc.t[i]-sc.t[i-i%5],dt)
        pose,v,_=w.advance(pose,v,action['accel'],action['steer'],dt)
        prev=actors
    return dict(end=i,hit=hit,right_lane_m=sc.lane(pose),end_speed_mps=v,max_tangent_adjust_m=peak)

def archive(sc,arm):
    rows=w.read(J/'work/sd_live_native'/arm/'rollout.json')['states']
    prior=None;start=None;checks=[];pose_errors=[];vector_errors=[];speed_errors=[];time_errors=[];status_errors=[]
    for i,r in enumerate(rows):
        if 'sparsedrive' not in r:continue
        rec=r['sparsedrive']
        assert r['raw']==i and rec['raw']==i
        assert abs(rec['timestamp_s']-sc.t[i])<1e-6
        E=sc.rear(i,r['actors']['ego'])
        if start is None:start=E
        m,e=pose_and_status(np.linalg.solve(start,E),r['speed'],r['rate'])
        status_errors.append(e)
        h=rec['pose_check']
        if prior is None:assert not h['history']
        else:
            j,old,old_m=prior;assert h['history']
            time_errors.append(abs(sc.t[i]-sc.t[j]-.5))
            pose_errors.append(maxabs(np.array(h['prev_to_current'])-np.linalg.solve(E@F,old@F)))
            assert maxabs(np.array(h['prev_to_current'])-np.linalg.inv(m)@old_m)<1e-5
        prior=(i,E,m)
        native=np.asarray(rec['plan_native'])
        p=np.asarray(r['plan'])
        assert maxabs(np.asarray(rec['plan_streetworld'])-BIAS-p)<1e-6
        vector_errors.append(maxabs(native@A[:2,:2].T-p))
        speed_errors.append(abs(rec['speed']-r['speed']))
        if i>=10:
            angle=sc.offset-r['actors']['ego'][2]
            half=p[0]
            dt=sc.t[i+5]-sc.t[i]
            start_acc=rows[i-1]['applied']['accel'] if i>10 else 0.
            v=r['speed'];s=0.;a=start_acc
            for j in range(i,i+5):
                tick=sc.t[j+1]-sc.t[j]
                a=max(-6.,a-6.*tick)
                s+=tick*(v+.5*a*tick)
                v+=a*tick
            checks.append(dict(raw=i,ego_speed_mps=r['speed'],heading_right_deg=math.degrees(angle),
                first_knot_m=float(dist(half)),implied_mean_mps=float(dist(half))/.5,
                straight_min_m=s,straight_excess_m=s-float(dist(half)),time_error_m=abs(dt-.5)*r['speed'],
                avg_right_at_1s_m=p[1,0],native_right_at_1s_m=native[1,0],
                map_right_at_1s_m=p[1,0]*math.cos(angle)+p[1,1]*math.sin(angle)))
    assert maxabs(pose_errors)<1e-4 and maxabs(vector_errors)<1e-6 and maxabs(speed_errors)==0 and maxabs(status_errors)<1e-5
    return dict(observations=len(vector_errors),history_pairs=len(pose_errors),max_history_error=maxabs(pose_errors),
            max_time_error_s=maxabs(time_errors),max_speed_receipt_error=maxabs(speed_errors),
            max_velocity_rotation_error=maxabs(status_errors),max_plan_vector_error_m=maxabs(vector_errors),
            controls={kind:play(sc,rows,kind,arm=='L1') for kind in ['archive','lever_tangent','planar_inverse']},
            decisions=checks)

def main():
    assert __debug__
    files,methods=pin_sources()
    all_rows=w.read(D.parent/'diag/real_data/pairs.json')['frames']
    sc=w.Scene()
    result=dict(schema='scene065-sd-coordinate-audit-v1',model_forwards=0,sha256=files,track_sha=w.TRACK,
            status_access_methods=methods,command='straight',camera_order=parser.CAMERA_ORDER,
            virtual_lidar_offset_rf_m=BIAS.tolist(),sensor_vector_rotation=A.tolist(),references={},archive={})
    for phase in (0,4):
        rows=[r for r in all_rows if r['raw']%5==phase]
        assert [r['raw'] for r in rows]==list(range(phase,131+phase,5))
        result['references'][str(phase)]=dict(parser=clocks_and_rays(sc,rows),labels=labels(sc,rows))
    for arm in ('base','L1'):result['archive'][arm]=archive(sc,arm)
    w.write(D/'coordinates.json',result)
    print(json.dumps({**result,'sha256':None,'archive':{k:{**v,'decisions':v['decisions'][:1]} for k,v in result['archive'].items()}},indent=2))
if __name__=='__main__':main()

