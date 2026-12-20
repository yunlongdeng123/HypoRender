"""Create RGB+CAN observations on the host. Labels are kept outside packets/."""
from pathlib import Path
import cv2, hashlib, json, sys
import numpy as np
from scipy.spatial.transform import Rotation as R
from observation import BASE,FRONT,BACK
sys.path.insert(0,str(BASE.parent/'ego_ped_search_20261220'))
from read_scene import frames,digest

SOURCE='91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8'
CTX='7458568461947999548_700_000_720_000'
# vehicle front/left/up to optical right/down/forward
OPT=np.eye(4)
OPT[:3,:3]=[[0,-1,0],[0,0,-1],[1,0,0]]
def tr(x): return np.array(x.transform).reshape(4,4)
def prepare(src, selected,center=False):
    cv2.setNumThreads(2)
    assert digest(src)==SOURCE
    out=BASE/('packets' if center else 'full')
    out.mkdir(exist_ok=True)
    maps={}
    poses=[]
    clock=[]
    for raw,m in enumerate(frames(src)):
        assert m.context.name==CTX
        imgs={i.name:i for i in m.images if i.name in (1,2,3)}
        if raw==0: origin=np.linalg.inv(tr(m.pose))
        last=max(imgs.values(),key=lambda i:i.pose_timestamp)
        stamp=last.pose_timestamp
        vehicle=tr(last.pose)
        pose=origin@vehicle
        poses.append(pose)
        clock.append(stamp)
        if raw not in selected: continue
        assert raw>=2 and stamp-clock[-2]<.12 and stamp-clock[-2]>.08
        # Use only the last half second of odometry at decision time.
        n=min(6,len(poses))
        q=np.array(poses[-n:])
        dt=np.array(clock[-n:])-stamp
        co=np.polynomial.polynomial.polyfit(dt,q[:,:3,3],2)
        acc=2*co[2]
        v=co[1]
        omega=(R.from_matrix(poses[-2][:3,:3].T@pose[:3,:3]).as_rotvec()/-dt[-2])
        speed=(pose[:3,:3].T@v)[0]
        steer=0. if abs(speed)<.3 else np.arctan(2.8*omega[2]/speed)
        state=dict(ego_rot=R.from_matrix(pose[:3,:3]).as_euler('XYZ').tolist(),ego_pos=pose[:3,3].tolist(),
            angular_velocity=omega.tolist(),linear_velocity=v.tolist(),linear_acceleration=acc.tolist(),
            ego_steer=float(steer),relative_timestamp=stamp-clock[0],current_timestamp=stamp,
            timestamp=stamp-clock[0],command=2,scene_token='waymo-train-692',cam_params={})
        hashes={}
        lag={}
        for c in m.context.camera_calibrations:
            if c.name not in imgs:continue
            name=FRONT[c.name-1]
            im=imgs[c.name]
            lag[name]=stamp-im.pose_timestamp
            assert 0<=lag[name]<.05
            fx,fy,cx,cy,*dist=c.intrinsic
            K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
            # Preserve the full vertical FOV including feet near the kerb.
            # Use the same scale for both axes and all cameras.
            scale=1600/c.width if center else 880/c.height
            dx=(1600-c.width*scale)/2
            dy=(900-c.height*scale)/2
            Knew=np.array([[scale,0,(scale-1)*.5+dx],[0,scale,(scale-1)*.5+dy],[0,0,1.]])@K
            key=(name,tuple(c.intrinsic))
            if key not in maps:maps[key]=cv2.initUndistortRectifyMap(K,np.array(dist),None,Knew,(1600,900),cv2.CV_16SC2)
            corrected=cv2.remap(cv2.imdecode(np.frombuffer(im.image,np.uint8),1),*maps[key],cv2.INTER_LINEAR)
            ok,png=cv2.imencode('.png',corrected,[cv2.IMWRITE_PNG_COMPRESSION,1])
            assert ok
            file=out/f'raw{raw:03d}_{name}.png'
            file.write_bytes(png)
            hashes[name]=hashlib.sha256(png).hexdigest()
            e=OPT@np.linalg.inv(tr(c.extrinsic))@np.linalg.inv(tr(im.pose))@vehicle
            state['cam_params'][name]=dict(K=Knew.tolist(),ego2camera=e.tolist())
        for c,deg in zip(BACK,(180,125,-125)):
            T=np.eye(4)
            T[:3,:3]=R.from_euler('z',deg,degrees=True).as_matrix()
            T[:3,3]=[-.5,0,1.8]
            state['cam_params'][c]=dict(K=state['cam_params']['FRONT']['K'],ego2camera=(OPT@np.linalg.inv(T)).tolist())
        packet=dict(state=state,raw=raw,rgb=hashes,age_s=lag,projection='full-height-v2',decision_lag_s=stamp-m.timestamp_micros*1e-6,
                    missing=list(BACK),source=SOURCE)
        if center:packet.pop('projection')
        (out/f'raw{raw:03d}.json').write_text(json.dumps(packet,allow_nan=False))
        print(raw,round(speed,3), flush=True)
        if raw==max(selected): break
    assert raw==max(selected)
if __name__=='__main__':
    center='--center' in sys.argv
    selected={int(x) for x in sys.argv[1:] if x!='--center'}
    prepare(BASE/'scene.tfrecord',selected or set(range(35,131)),center)
