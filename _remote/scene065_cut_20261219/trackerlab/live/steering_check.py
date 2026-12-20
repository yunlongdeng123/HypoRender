"""Post-hoc checks of plan and command signs. No renderer or model forward."""
import sys,os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json, math, runpy,types
import numpy as np
from loop import run,J,D
from world import read,h,Scene,advance,unit,ARM,WB
SW=J.parent/'streetworld_recam_20261212/official/repo'
LA=J.parent/'ego692_e2e_20261220/uniad/policy_launcher'
sys.path.insert(0,str(SW))
# Keep StreetWorld trajectory interpolation, state cost, saturation and iLQR untouched.
# Only adapt the environment parent (normally requiring the full simulator) to a fixed state.
class Parent:
    def __init__(self,manager,config,enable):
        self.step_manager=manager; self.config=config
    def reset(self,controller,*args,**kwargs):self.controller=controller
proxy=types.ModuleType('streetworld.policy.env_input_policy')
proxy.EnvInputPolicy=Parent
sys.modules[proxy.__name__]=proxy
policy_path=SW/'streetworld/policy/env_input_ilqr_policy.py'
Policy=runpy.run_path(str(policy_path))['EnvInputILQRPolicy']
convert=runpy.run_path(str(LA/'common/trajectory.py'))['lidar_to_ego_front_left']
ns=types.SimpleNamespace
def ilqr(front_left,v,steer):
    manager=ns(step_size=20000,current_timestamp=0,key_step=True)
    agent=Policy(manager,dict(smooth=False,max_acceleration=3.,trajectory_dt=.5,control_dt=.1))
    car=ns(max_steering=np.degrees(.40),FRONT_WHEELBASE=WB-ARM,REAR_WHEELBASE=ARM,
           transform=np.eye(4),speed=v,steering=steer/.4)
    agent.reset(car,0,None,None)
    action=agent.act(front_left)
    return float(action[0]*.4),float(action[1]*3.)

def fixed(plans,rows,sc):
    # Frozen model plans, no feedback. Continue to recorded termination even if contact changes.
    tracker=run.Tracker()
    ego=rows[10]['actors']['ego'];v=rows[10]['speed']
    for i in range(10,len(rows)-1):
        if i%5==0:tracker.set_plan(plans[i],ego,v)
        dt=sc.t[i+1]-sc.t[i]
        cmd=tracker.command(ego,v,sc.t[i]-sc.t[i-i%5],dt)
        ego,v,_=advance(ego,v,cmd['accel'],cmd['steer'],dt)
    return dict(lane_right_m=sc.lane(ego),heading_rad=ego[2],speed=v)

def inspect(label,sc):
    folder=J/'work/sd_live_native'/label; driver=read(folder/'driver.json')
    rows=read(folder/'rollout.json')['states'];m=np.array(driver['lidar_to_common'])
    F=np.array([[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,1.8],[0.,0.,0.,1.]])@m
    samples=[]; plans={};absolute={};zero={};camera={};max_err=0.
    for r in rows:
        i=r['raw']
        if 'plan' not in r:continue
        p=r['sparsedrive'];plan=np.asarray(r['plan']);native=np.asarray(p['plan_native'])
        official=convert(native,F)
        published=np.column_stack([-official[:,1],official[:,0]])
        err=float(np.max(abs(published-np.asarray(p['plan_streetworld']))))
        max_err=max(max_err,err)
        assert err<1.e-5 and np.allclose(published-[0.,.943713],plan,atol=3.e-6)
        plans[i]=plan;absolute[i]=published;zero[i]=plan.copy();zero[i][:,0]=0.
        sensor=read(folder/f'raw{i:03}'/'sensor.json')
        T=sc.rear(i,r['actors']['ego'])
        for cam,v in sensor['views'].items():
            R=np.asarray(v['T_map_camera'])[:3,:3]; K=np.asarray(v['K'])
            yaw=np.rad2deg(np.arctan2(R[1,2],R[0,2])-r['actors']['ego'][2])
            cam_from_ego=np.linalg.solve(v['T_map_camera'],T)
            rays=np.array([[20.,0.,0.,1.],[20.,-1.,0.,1.]]).T
            uv=K@(cam_from_ego@rays)[:3]
            dx=float(np.diff(uv[0]/uv[2])[0])
            assert abs(np.linalg.det(R)-1)<1.e-4 and dx>0.
            camera.setdefault(cam,[]).append([yaw,dx])
        if i<10:continue
        prev=rows[i-1].get('applied',{}).get('steer',0.)
        official_steer,official_accel=ilqr(official,r['speed'],prev)
        delta_steer,_=ilqr(np.column_stack((plan[:,1],-plan[:,0])),r['speed'],prev)
        samples.append(dict(raw=i,network_right_1s_m=native[1,0],right_1s_m=plan[1,0],
                       tracker_steer=r['applied']['steer'],ilqr_steer=official_steer,
                       ilqr_accel=official_accel,ilqr_displacement_steer=delta_steer,
                       observed_right_m=r['ego_to_lane_m'],heading_rad=r['actors']['ego'][2]))
    a=fixed(plans,rows,sc)
    assert abs(a['lane_right_m']-rows[-1]['ego_to_lane_m'])<1e-8
    return dict(rollout_sha=h((folder/'rollout.json').read_bytes()),samples=samples,
        official_max_abs_m=max_err,observed_end_raw=rows[-1]['raw'],camera_summary={
            k:dict(yaw_range_deg=[float(min(x[0] for x in vals)),float(max(x[0] for x in vals))],
                   min_rightward_image_shift_px_per_m_at20m=float(min(x[1] for x in vals))) for k,vals in camera.items()},
        sign_agreement=sum(x['tracker_steer']*x['ilqr_steer']>0 for x in samples),
        fixed_plans=dict(actual=a,with_constant_offset=fixed(absolute,rows,sc),zero_lateral=fixed(zero,rows,sc)))

if __name__=='__main__':
    sc=Scene()
    out=dict(type='fixed plans and recorded states, no counterfactual model inference',
             references={str(p.relative_to(J.parent)):h(p.read_bytes()) for p in (policy_path,
                  SW/'streetworld/utils/ilqr/lqr_solver.py',SW/'streetworld/obs/state_obs.py',
                  LA/'common/trajectory.py',LA/'sparsedrive/dataparser.py')})
    assert h((LA/'sparsedrive/dataparser.py').read_bytes())==h((D.parent/'sparsedrive/parser_vendor.py').read_bytes())
    for label in ('base','L1'):
        res=out[label]=inspect(label,sc)
        print(label,'official_error',res['official_max_abs_m'],'agreement',res['sign_agreement'],len(res['samples']),res['fixed_plans'])
        print([(s['raw'],round(s['tracker_steer'],4),round(s['ilqr_steer'],4),round(s['ilqr_displacement_steer'],4)) for s in res['samples']])
    (D/'steering_check.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')

