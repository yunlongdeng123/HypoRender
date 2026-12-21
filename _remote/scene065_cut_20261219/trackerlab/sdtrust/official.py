"""Real SparseDrive-S Stage 2 test transforms with the scene-065 sensor bridge.
This imports no model or labels. Official nuScenes dataset *operators* run on
Waymo imagery with fixed rig, zero rear frames and the same straight command.
"""
import ast
import copy
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

D = Path(__file__).resolve().parent
T = D.parent
J = T.parent
V = T / "sparsedrive"
DATA = V / "src/projects/mmdet3d_plugin/datasets"
PIPE = DATA / "pipelines"
CFG = V / "src/projects/configs/sparsedrive_small_stage2.py"
CONV = V / "src/tools/data_converter/nuscenes_converter.py"
DS = DATA / "nuscenes_3d_dataset.py"


def sha(x):
    return hashlib.sha256(x.read_bytes() if isinstance(x,Path) else x).hexdigest()


def nodes(path):
    return ast.parse(path.read_text()).body


@lru_cache(None)
def pipeline():
    import mmcv
    import pyquaternion
    from mmcv.parallel import DataContainer
    from mmdet.datasets.pipelines import Collect, to_tensor
    # Avoid duplicate registry writes and unrelated annotation/evaluation imports.
    # Keep class bodies and the two dataset methods intact, without decorators.
    env=dict(np=np,Image=Image,mmcv=mmcv,torch=torch,DC=DataContainer,
             to_tensor=to_tensor,Collect=Collect,copy=copy,pyquaternion=pyquaternion)
    cfg=mmcv.Config.fromfile(str(CFG))
    conf=cfg.data.test
    expected=['LoadMultiViewImageFromFiles','ResizeCropFlipImage','NormalizeMultiviewImage',
              'NuScenesSparse4DAdaptor','Collect']
    assert conf.test_mode and [x.type for x in conf.pipeline]==expected
    for src in [PIPE/'loading.py',PIPE/'augment.py',PIPE/'transform.py',DS]:
        selected=[]
        for obj in nodes(src):
            if not isinstance(obj,ast.ClassDef):continue
            if obj.name=='NuScenes3DDataset':
                selected.extend(m for m in obj.body if isinstance(m,ast.FunctionDef) and
                                m.name in ('get_augmentation','get_data_info'))
            elif obj.name in expected:
                obj.decorator_list=[]
                selected.append(obj)
        exec(compile(ast.Module(body=selected,type_ignores=[]),str(src),'exec'),env)
    camera=next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(CONV.read_text()))
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='camera_types')
    F=next(ast.literal_eval(n.value.args[0]) for n in nodes(V/'parser_vendor.py') if
           isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='FIXED_LIDAR_TOP_TO_EGO')
    operators=[]
    for stage in conf.pipeline:
        kw=dict(stage)
        operators.append(env[kw.pop('type')](**kw))
    return SimpleNamespace(ops=operators,env=env,conf=conf,order=camera,
                           lidar=np.asarray(F,dtype=np.float32).astype(float))


def quaternion(M):
    x,y,z,w=Rotation.from_matrix(M[:3,:3]).as_quat()
    return [w,x,y,z]


def bridge(frame,arm,first,rear,ref):
    # Exactly the existing physical rig. The 1600x900 adaptation is external
    # to the native test pipeline, which starts with BGR images at this shape.
    F=ref.lidar
    T0=np.asarray(first['T_map_ego'],float)
    Tw=np.asarray(frame['T_map_ego'],float)
    pose=np.linalg.solve(T0,Tw)
    stamp=int(frame['timestamp_us'])-int(first['timestamp_us'])
    variant=frame['variants'][arm]
    info=dict(token=str(frame['raw']),map_location=None,lidar_path=None,sweeps=[],
              map_annos={},timestamp=stamp,
              lidar2ego_translation=F[:3,3],lidar2ego_rotation=quaternion(F),
              ego2global_translation=pose[:3,3],ego2global_rotation=quaternion(pose),
              ego_status=np.array([0.,0.,0.,0.,0.,frame['yaw_rate'],frame['speed'],0.,0.,0.],np.float32),
              cams={})
    bgr=hashlib.sha256()
    for cam in ref.order:
        key=cam[4:].lower()
        if key.startswith('front'):
            rec=variant['views'][key]
            path=J/rec['path']
            assert sha(path)==rec['sha256']
            image=cv2.imread(str(path))
            h,w=image.shape[:2]
            image=cv2.resize(image,(1600,900),interpolation=cv2.INTER_LINEAR)
            assert sha(image)==rec['bgr']
            bgr.update(image)
            sx,sy=1600./w,900./h
            scale=np.array([[sx,0,(sx-1)*.5],[0,sy,(sy-1)*.5],[0,0,1.]])
            k=scale@np.asarray(frame['rig'][key]['K'])
            extrinsic=np.linalg.solve(Tw@F,np.asarray(frame['rig'][key]['T_map_camera']))
        else:
            r=rear[cam]['intrinsic']
            k=np.array([[800/math.tan(.5*r['fovx']),0,2*r['cx']],
                        [0,450/math.tan(.5*r['fovy']),2*r['cy']],[0,0,1.]])
            extrinsic=np.linalg.inv(np.asarray(rear[cam]['l2c']))
            image=np.zeros((900,1600,3),np.uint8)
        # mmcv.imread accepts an in-memory ndarray and returns it unchanged.
        info['cams'][cam]=dict(data_path=image,
            sensor2lidar_rotation=extrinsic[:3,:3],sensor2lidar_translation=extrinsic[:3,3],
            cam_intrinsic=k)
    assert bgr.hexdigest()==variant['bgr']
    dataset=SimpleNamespace(data_infos=[info],modality=dict(use_camera=True),
        anno2geom=lambda _: {},get_ann_info=lambda _:dict(gt_ego_fut_cmd=np.array([0,0,1],np.float32)),
        data_aug_conf=ref.conf.data_aug_conf,test_mode=True)
    raw=ref.env['get_data_info'](dataset,0)
    raw['aug_config']=ref.env['get_augmentation'](dataset)
    return raw,bgr.hexdigest()


def _convert(frame,arm,first,rear,audit=False):
    ref=pipeline()
    data,digest=bridge(frame,arm,first,rear,ref)
    pre=np.stack(data['lidar2img'])
    augmented=data['aug_config']
    stages={}
    for i,op in enumerate(ref.ops):
        data=op(data)
        if audit and i==0:
            stages['loader_max']=float(max(np.max(abs(a-b)) for a,b in zip(data['img'],data['filename'])))
        if audit and i==1:
            from parser_vendor import RESIZE,CROP
            refs=[]
            for im in data['filename']:
                crop=Image.fromarray(im[:,:,::-1]).resize((int(1600*RESIZE),int(900*RESIZE))).crop(tuple(CROP.tolist()))
                refs.append(np.asarray(crop,np.float32))
            stages['resize_crop_max']=float(max(np.max(abs(im[:,:,::-1]-r)) for im,r in zip(data['img'],refs)))
        if audit and i==2:
            from parser_vendor import IMAGE_MEAN,IMAGE_STD
            diff=np.array([a-(b-IMAGE_MEAN)/IMAGE_STD for a,b in zip(data['img'],refs)])
            stages.update(normalize_max=float(np.max(abs(diff))),normalize_mae=float(np.mean(abs(diff))))
    # Project batch adapter expects unbatched tensors plus raw metadata.
    sample={k:data[k].data for k in ('img','ego_status','gt_ego_fut_cmd')}
    sample.update({k:torch.as_tensor(data[k],dtype=torch.float32) for k in ('timestamp','image_wh','projection_mat')})
    sample['img_metas']=data['img_metas'].data
    for key in ('T_global','T_global_inv'):
        sample[key]=torch.as_tensor(sample['img_metas'][key],dtype=torch.float32)
    sample.update(gt_ego_fut_trajs=torch.zeros((6,2)),gt_ego_fut_masks=torch.zeros(6))
    assert sample['img'].shape==(6,3,256,704)
    assert all(torch.isfinite(v).all() for v in sample.values() if torch.is_tensor(v))
    # The independent projections are evaluated in front of each sensor.
    points=np.array([[0,10,0,1],[3,10,0,1],[-3,10,0,1],[0,30,0,1]],float).T
    m=np.eye(4)
    m[0,0]=m[1,1]=augmented['resize']
    m[:2,2]=-np.array(augmented['crop'][:2])
    p=m@pre[:3]@points
    q=sample['projection_mat'].numpy()[:3]@points
    valid=p[:,2]>2.
    err=abs(q[:,:2,:]/q[:,2:3,:]-p[:,:2,:]/p[:,2:3,:])
    receipt=dict(raw=frame['raw'],timestamp_s=float(sample['img_metas']['timestamp']),
        bgr_sha256=digest,image_tensor_sha256=sha(sample['img'].contiguous().numpy()),
        projection_check_px=float(err.transpose(0,2,1)[valid].max()))
    return sample,receipt,stages


def sample(frame,arm,first,rear):
    return _convert(frame,arm,first,rear)[0]


def parse(frame,arm,first,rear):
    return _convert(frame,arm,first,rear)[:2]


def rays(a,b):
    # Probe only in-image rays and strictly positive camera depths. Unproject
    # through native test projection, then reproject through the adapter.
    uv=np.array([[u*z,v*z,z,1] for z in (2,10,50)
                 for u in (0,176,352,528,703) for v in (0,64,128,192,255)]).T
    ra=np.linalg.solve(a.numpy().astype(float),np.broadcast_to(uv,(6,*uv.shape)))
    rb=b.numpy().astype(float)@ra
    assert np.min(rb[:,2])>1.99
    return abs(rb[:,:2]/rb[:,2:3]-uv[:2]/uv[2:3]).max(axis=(1,2))


def audit():
    import os
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sys.path[:0]=[str(T/'diag'),str(V)]
    import real, adapter, parser_vendor as pv, mmcv, mmdet, PIL
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    ref=pipeline()
    rear=json.loads((J/'uniad/rear.json').read_bytes())['rear']
    augment=ref.env['get_augmentation'](SimpleNamespace(data_aug_conf=ref.conf.data_aug_conf,test_mode=True))
    assert ref.order==['CAM_'+x for x in pv.CAMERA_ORDER]
    assert augment['resize']==pv.RESIZE and list(augment['crop'])==pv.CROP.tolist()
    assert not augment['flip'] and augment['rotate']==0
    paths=[Path(__file__).resolve(),CFG,DS,CONV,PIPE/'loading.py',PIPE/'transform.py',
           PIPE/'augment.py',V/'adapter.py',V/'parser_vendor.py',T/'diag/real.py',real.INDEX,
           J/'uniad/rear.json']
    env=dict(torch=torch.__version__,mmcv=mmcv.__version__,mmdet=mmdet.__version__,
             pillow=PIL.__version__,cv2=cv2.__version__,numpy=np.__version__)
    summary=dict(schema='scene065-sd-test-bridge-v1',device='cpu',model_calls=0,versions=env,
                 sha256={str(p.relative_to(J)):sha(p) for p in paths},
                 operators=[dict(stage) for stage in ref.conf.pipeline],
                 augmentation=augment,camera_order=ref.order,
                 sensor_bridge=dict(source='Waymo scene-065, measured and unedited 35K renders',
                     front='480x320 BGR -> cv2 bilinear 1600x900, K adjusted for pixel centers',
                     rear='3 black BGR placeholders with stored calibration, normalized as images',
                     timestamp='relative seconds, both emitted tensors float32, metadata float64',
                     pose='same fixed lidar2ego rig, global relative to first ego; official metadata float64 vs parser float32',
                     ego_status='ego [0,0,0,0,0,yaw_rate,speed,0,0,0], not nuScenes CAN bus',
                     command='straight [0,0,1], no future labels or map input',
                     wrapper='same unbatched API, dummy zero future tensors retained for compatibility'),
                 official='Dataset methods get_data_info and get_augmentation + config-selected test transforms incl mmdet Collect, extracted with AST without plugin registration. Waymo bridge substitutes nuScenes data and file paths with in-memory BGR, no model calls.',
                 projection='Per camera max absolute pixel error across 5 x 5 grid at 2, 10, 50 m optical depth, backprojected by reference and projected by adapter.',
                 rows=[])
    rows=summary['rows']
    for phase in (0,4):
        fs=real.frames(phase)
        for arm in ('real','native'):
            previous=None
            for f in fs:
                a,r,stats=_convert(f,arm,fs[0],rear,True)
                b,q=adapter.parse(f,arm,fs[0],rear)
                assert a.keys()==b.keys() and a['img_metas'].keys()==b['img_metas'].keys()
                assert r['bgr_sha256']==q['bgr_sha256']==f['variants'][arm]['bgr']
                for key in a.keys()-{'img_metas'}:
                    assert a[key].shape==b[key].shape and a[key].dtype==b[key].dtype
                    stats[key]=float((a[key]-b[key]).abs().max())
                for key,value in a['img_metas'].items():
                    stats['meta_'+key]=float(np.max(abs(value-b['img_metas'][key])))
                stats['timestamp_f32_error_s']=abs(float(a['timestamp'])-r['timestamp_s'])
                delta=0.
                dt=0.
                if previous:
                    A,B=previous
                    delta=float(np.max(abs(a['img_metas']['T_global_inv']@A['T_global']-
                                           b['img_metas']['T_global_inv']@B['T_global'])))
                    dt=abs(float(b['timestamp']-np.float32(B['timestamp']))-
                           (a['img_metas']['timestamp']-A['timestamp']))
                stats.update(temporal_pose=delta,temporal_dt_f32_error_s=dt)
                previous=a['img_metas'],b['img_metas']
                px=rays(a['projection_mat'],b['projection_mat'])
                stats.update(front_px=float(max(px[:3])),rear_px=float(max(px[3:])))
                rows.append(dict(raw=f['raw'],arm=arm,bgr_sha256=r['bgr_sha256'],
                                 official_image_sha256=r['image_tensor_sha256'],
                                 adapter_image_sha256=q['image_tensor_sha256'],px=px.tolist(),diff=stats))
                del a,b
            print(phase,arm,len(rows),flush=True)
    summary.update(n=len(rows),n_same_image=sum(x['official_image_sha256']==x['adapter_image_sha256'] for x in rows),
                   max_abs={k:max(x['diff'][k] for x in rows) for k in sorted(rows[0]['diff'])},
                   max_px_by_camera=np.max([x['px'] for x in rows],axis=0).tolist())
    assert summary['sha256'][str(Path(__file__).resolve().relative_to(J))]==sha(Path(__file__))
    (D/'official.json').write_text(json.dumps(summary,allow_nan=False,separators=(',',':'))+'\n')
    print(summary['n'],summary['n_same_image'],summary['max_abs'])


if __name__=='__main__':
    audit()

