"""Compare unmodified UniAD_SIM and the CAN delta path on identical input histories."""
import sys,json,os
from pathlib import Path
import numpy as np
U=Path(__file__).resolve().parent
sys.path.insert(0,str(U.parent))
import world
import serve
from serve import Agent,WEIGHT,sha

def rows(sc,folder):
    source=json.loads((folder/'rollout.json').read_bytes())['states']
    for row in source:
        if 'plan' not in row:continue
        i=row['raw']
        p=folder/f'raw{i:03d}'/'sensor.json'
        rec=json.loads(p.read_bytes())
        assert rec['raw']==i and rec['actors']==row['actors']
        views={k:{f:d[f] for f in ('K','path','T_map_camera')} for k,d in rec['views'].items()}
        ego=sc.rear(i,row['actors']['ego'])
        yield row,dict(op='step',raw=i,views=views,T_map_ego=ego.tolist(),speed=row['speed'],yaw_rate=row['rate'],timestamp=sc.t[i])

def main(folder):
    sc=world.Scene()
    agent=Agent()
    model=agent.model.module
    lookup=model.get_bevs
    info={}
    def camera(img,metas,*args,**kwargs):
        can=metas[0]['can_bus']
        info.update(can_delta=[float(can[j]) for j in (0,1,-1)],has_prev=kwargs['prev_bev'] is not None)
        return lookup(img,metas,*args,**kwargs)
    def raw_reg(module,args,output):
        info['pre_sum']=output.detach().cpu().numpy().copy().reshape(6,2).tolist()
    model.get_bevs=camera
    model.planning_head.reg_branch.register_forward_hook(raw_reg)
    result=dict(weight=WEIGHT,source=folder.name,launcher_sha=sha(U/'serve.py'),steps=[],policy_dt=.5)
    for mode in ('original','pose_delta'):
        for label in ('base','L1'):
            agent.reset(label)
            T0=None
            for row,q in rows(sc,folder/label):
                T=np.array(q['T_map_ego'])
                if T0 is None:T0=T
                curr=np.linalg.inv(T0)@T
                vector=np.array([*curr[:2,3],np.degrees(np.arctan2(curr[1,0],curr[0,0]))])
                if q['raw']==0:prev=vector
                delta=vector-prev
                prev=vector
                if mode=='pose_delta':
                    # Enable official CAN subtraction only when UniAD has a real prior BEV.
                    model.prev_frame_info['prev_bev']=model.prev_bev
                out=agent.run(q)
                assert out['bgr_sha256']==row['uniad']['bgr_sha256']
                p=np.asarray(out['plan'])
                if mode=='original':assert np.allclose(p,row['plan'],rtol=0,atol=1e-5)
                elif not np.allclose(info['can_delta'],delta,rtol=0,atol=1e-4):raise ValueError((info,delta))
                step=dict(raw=q['raw'],label=label,mode=mode,speed=row['speed'],expected_delta=delta.tolist(),
                          plan=p.tolist(),track_count=len(out['tracks']),reserved_MiB=out['reserved_MiB'],
                          input_sha256=out['bgr_sha256'],cum_to_plan_max=float(np.abs(p-np.cumsum(info['pre_sum'],axis=0)).max()),**info)
                result['steps'].append(step)
                print(mode,label,q['raw'],np.round(delta,3),np.round(info['can_delta'],3),np.round(p[:,1],3),step['track_count'],flush=True)
    print(json.dumps(result,allow_nan=False,indent=1),file=serve.OUT,flush=True)
if __name__=='__main__':main(U.parent/'work'/os.environ.get('INPUT_CASE','pilot1'))
