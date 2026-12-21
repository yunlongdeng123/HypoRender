"""Three synchronous observations for 692 policies. No target positions or task labels."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent
HI = ROOT.parent/'hires'
E = ROOT.parents[1]/'ego692_e2e_20261220'
OUT = ROOT/'drive'
sys.path.insert(0,str(E))
from observation import FRONT, BACK, KEYS, STATE

MODELS = ('uniad','sparsedrive')
ARMS = ('camera','native','recam')
TIMES = list(range(5,198,5))
A = np.array([[1.375,0.,140.1875],[0.,1.375,10.1875],[0.,0.,1.]])
DENSE = '77235fc9a48599c3686f8d3eb419332bf300a66df710a458d2080b4c21b3ca63'
SOURCE = '91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8'
SCENE = '7458568461947999548_700_000_720_000'
cv2.setNumThreads(1)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as fd:
        for chunk in iter(lambda:fd.read(4194304),b''):
            h.update(chunk)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def object_hash(obj):
    return digest(json.dumps(obj,sort_keys=True,allow_nan=False).encode())


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp=path.with_suffix(f'.{time.time_ns()}.tmp')
    with tmp.open('x') as fd:
        json.dump(data,fd,indent=2,allow_nan=False)
        fd.write('\n')
        fd.flush()
        os.fsync(fd.fileno())
    tmp.replace(path)


def realpath(raw):
    return HI/'prepared'/('holdout' if raw%5==4 else 'train')/f'{raw:03d}.npz'


def prepare():
    from prepare import frames, OPT, tr
    src=ROOT.parent/'data/source.tfrecord'
    if not src.exists():
        src=E/'scene.tfrecord'
    require(sha(src)==SOURCE, 'WOD source hash')
    data=read(HI/'data.json')
    require(data['source_sha256']==SOURCE and data['dimensions']==[960,640], 'camera packets')
    require(sha(HI/'data.json')==read(HI/'output/plan.json')['files']['data.json'], 'view manifest changed')
    origin=np.load(ROOT.parent/'motion.npz',allow_pickle=False)['origin']
    # Only the local coordinate origin is needed. Observations contain no actor labels.
    poses=[]
    clock=[]
    rows={}
    worst=0.
    checked=0
    for raw,frame in enumerate(frames(src)):
        require(frame.context.name==SCENE,'scene')
        if raw==0:
            inv=np.linalg.inv(tr(frame.pose))
        images={im.name:im for im in frame.images if im.name in (1,2,3)}
        latest=max(images.values(),key=lambda x:x.pose_timestamp)
        vehicle=tr(latest.pose)
        pose=inv@vehicle
        poses.append(pose)
        stamp=latest.pose_timestamp
        clock.append(stamp)
        row=data['samples'][raw]
        require(row['n']==raw and row['front_s']==images[1].pose_timestamp, 'clock')
        path=realpath(raw)
        require(sha(path)==row['packet'],'camera file hash')
        with np.load(path,allow_pickle=False) as z:
            K,V=z['K'],z['view']
            require(z['rgb'].shape==(3,640,960,3) and z['valid'].shape==(3,640,960),'real frame')
        relative_vehicle=vehicle.copy()
        relative_vehicle[:3,3]-=origin
        cameras={}
        age={}
        for cal in frame.context.camera_calibrations:
            if cal.name not in images:
                continue
            k=cal.name-1
            name=FRONT[k]
            im=images[cal.name]
            age[name]=stamp-im.pose_timestamp
            require(0<=age[name]<.05,'exposure age')
            T=OPT@np.linalg.inv(tr(cal.extrinsic))@np.linalg.inv(tr(im.pose))@vehicle
            fx,fy,cx,cy=cal.intrinsic[:4]
            transform=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1.]])
            np.testing.assert_allclose(K[k],transform@np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]),atol=1e-9,rtol=0)
            worst=max(worst,float(np.max(np.abs(T-V[k]@relative_vehicle))))
            cameras[name]={'ego2camera':T.tolist(),'K':(A@K[k]).tolist()}
        if raw<5:
            continue
        # Exact reproduction of prepare.py, v2 at the latest front exposure.
        dt=np.array(clock[-6:])-stamp
        q=np.array(poses[-6:])
        co=np.polynomial.polynomial.polyfit(dt,q[:,:3,3],2)
        v,acc=co[1],2*co[2]
        omega=R.from_matrix(poses[-2][:3,:3].T@pose[:3,:3]).as_rotvec()/-dt[-2]
        speed=(pose[:3,:3].T@v)[0]
        steer=0. if abs(speed)<.3 else np.arctan(2.8*omega[2]/speed)
        for c,deg in zip(BACK,(180,125,-125)):
            T=np.eye(4)
            T[:3,:3]=R.from_euler('z',deg,degrees=True).as_matrix()
            T[:3,3]=[-.5,0,1.8]
            cameras[c]=dict(K=cameras['FRONT']['K'],ego2camera=(OPT@np.linalg.inv(T)).tolist())
        state=dict(ego_rot=R.from_matrix(pose[:3,:3]).as_euler('XYZ').tolist(),ego_pos=pose[:3,3].tolist(),
                   angular_velocity=omega.tolist(),linear_velocity=v.tolist(),linear_acceleration=acc.tolist(),
                   ego_steer=float(steer),relative_timestamp=stamp-clock[0],current_timestamp=stamp,
                   timestamp=stamp-clock[0],command=2,scene_token='waymo-train-692',cam_params=cameras)
        reference=E/'full'/f'raw{raw:03d}.json'
        if reference.exists():
            original=read(reference)
            require(original['projection']=='full-height-v2' and original['source']==SOURCE, 'old observations')
            for k in KEYS-{'scene_token','cam_params'}:
                np.testing.assert_allclose(state[k],original['state'][k],atol=1e-8,rtol=0)
            for c in FRONT+BACK:
                for k in ('K','ego2camera'):
                    np.testing.assert_allclose(cameras[c][k],original['state']['cam_params'][c][k],atol=1e-8,rtol=0)
            checked+=1
        if raw in TIMES:
            rows[str(raw)]=dict(raw=raw,age_s=age,state=state,packet=row['packet'])
    require(len(poses)==198 and checked>=96 and worst<1e-7,'exposure comparison')
    require([int(k) for k in rows]==TIMES,'time grid')
    require(max(abs(np.diff([clock[n] for n in TIMES])-.5))<.02,'history clock')
    out=dict(scene=SCENE,source=SOURCE,views=594,rows=rows,existing_packets=checked,
             pose_error=worst,order=FRONT,missing=list(BACK),canvas=[1600,900],active=[1320,880],
             transform=A.tolist(),sampling_hz=2,highres_manifest=sha(HI/'data.json'))
    write(OUT/'sensors.json',out)
    print('sensors',len(rows),'existing',checked,'pose error',worst,flush=True)


def index(arm):
    require(arm in ARMS,arm)
    if arm=='camera':
        return None
    path=ROOT/arm/'manifest.json'
    receipt=read(ROOT/'acceptance.json')
    require(receipt.get('passed') is True and receipt[arm+'_manifest_sha256']==sha(path),'acceptance mismatch')
    card=read(path)
    if arm=='native':
        require(card['checkpoint']==DENSE and card['poses']==sha(HI/'data.json'),'dense checkpoint')
    table={(x['raw'],x['camera']):x for x in card['rows']}
    require(len(card['rows'])==594 and set(table)=={(i,j) for i in range(198) for j in range(3)},'RGB coverage')
    return table


def generated(arm,raw,k,table):
    ref=table[(raw,k)]
    path=ROOT/arm/str(k)/f'{raw:03d}.png'
    require(Path(ref['path'])==path, 'unexpected image path')
    buf=path.read_bytes()
    require(digest(buf)==ref['sha256'],'file hash')
    rgb=cv2.imdecode(np.frombuffer(buf,dtype=np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()
    require(rgb.shape==(640,960,3) and digest(rgb.tobytes())==ref['rgb_sha256'],'decoded RGB hash')
    return rgb


def observation(arm,raw,table,sensors):
    require(raw in TIMES and arm in ARMS,'input id')
    row=sensors['rows'][str(raw)]
    path=realpath(raw)
    require(sha(path)==row['packet'],'packet binding')
    info=row['state'].copy()
    require(set(info)==KEYS and info['command']==2 and set(info['cam_params'])==set(FRONT+BACK),'public state')
    for k in STATE:
        info[k]=np.array(info[k],dtype=np.float64).reshape(3)
    info['cam_params']={c:{k:np.array(v,dtype=np.float32) for k,v in cam.items()}
                        for c,cam in info['cam_params'].items()}
    with np.load(path,allow_pickle=False) as z:
        valid=z['valid']
        frames=z['rgb'] if arm=='camera' else None
    images={}
    hashes={}
    for k,name in enumerate(FRONT):
        rgb=frames[k].copy() if arm=='camera' else generated(arm,raw,k,table)
        # Identical optical domain, including unsampled shutter-correction pixels.
        rgb[~valid[k]]=0
        canvas=np.zeros((900,1600,3),dtype=np.uint8)
        canvas[10:890,140:1460]=cv2.resize(rgb,(1320,880),interpolation=cv2.INTER_LINEAR)
        images[name]=canvas
        hashes[name]=digest(canvas.tobytes())
    for name in BACK:
        images[name]=np.zeros_like(canvas)
    return images,info,dict(raw=raw,state_sha256=object_hash(row['state']),input_sha256=hashes)


if __name__=='__main__':
    prepare()
