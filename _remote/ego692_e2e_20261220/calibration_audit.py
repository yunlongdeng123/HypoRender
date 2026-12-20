"""Independent offline check of full/ only. Ground truth stays outside policy inputs."""
from collections import defaultdict
from pathlib import Path
import hashlib, json, struct
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from waymo_open_dataset import dataset_pb2 as wod

ROOT = Path(__file__).resolve().parent
PED = '9tWcSOmR5vZDNsHHEMTrJA'
CTX = '7458568461947999548_700_000_720_000'
SOURCE = '91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8'
CAMS = ('FRONT','FRONT_LEFT','FRONT_RIGHT')
RANGE = range(70,105)
# Analytical replay of policy-launcher fcf47b39. No model, camera parser, or policy inputs are changed.
LIDAR=np.float32([[.0020332718,.99970406,.024241721,.943713],
                  [-.9999805,.002175657,-.005848639,0.],
                  [-.00589965,-.024229359,.99968904,1.84023],[0,0,0,1]])
MODELS={'ST-P3':(.3,46,480,224),'UniAD':(1.,0,1600,900),'VAD':(.8,0,1280,720)}


def need(q,msg):
    if not q:
        raise ValueError(msg)


def metadata(f):
    with f.open('rb') as h:
        for i in range(RANGE.stop):
            n=struct.unpack('<Q', h.read(8))[0]
            need(0<n<64000000, 'bad record size')
            h.seek(4,1)
            if i==0 or i in RANGE:
                m=wod.Frame.FromString(h.read(n))
                need(m.context.name==CTX,'wrong scene')
                yield i,m
            else:
                h.seek(n,1)
            h.seek(4,1)


def mat(t):
    return np.asarray(t.transform).reshape(4,4)


def center(box):
    return np.array([box.center_x, box.center_y, box.center_z, 1.])


def summary(data):
    return {k:float(v) for k,v in zip(('min','median','p95','max'), np.percentile(data,[0,50,95,100]))}


def optical_reference(c,cam_pose,world):
    # Waymo camera forward / left / up; solve with the physical optical center, in world axes.
    p=np.linalg.solve(cam_pose @ mat(c.extrinsic),world)
    return np.array([-p[1],-p[2],p[0]])


def camera_k(c):
    # Resize about the optical canvas center, preserving the full 880-pixel high image.
    fx,fy,cx,cy,*dist=c.intrinsic
    original=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    scale=880/c.height
    x=(cx-(c.width-1)/2)*scale+799.5
    y=(cy-(c.height-1)/2)*scale+449.5
    return original,np.asarray(dist),np.array([[scale*fx,0,x],[0,scale*fy,y],[0,0,1.]])


def project(k,p):
    uvz=k@p
    need(uvz[2]>0, 'target behind camera')
    return uvz[:2]/uvz[2]


def audit():
    src=ROOT/'scene.tfrecord'
    hh=hashlib.sha256()
    with src.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            hh.update(block)
    need(hh.hexdigest()==SOURCE,'scene digest')
    keys=defaultdict(list)
    caps={name:defaultdict(list) for name in CAMS}
    models={n:defaultdict(list) for n in MODELS}
    previous={}
    trace=[]
    packets=hashlib.sha256()
    for i,m in metadata(src):
        imgs={wod.CameraName.Name.Name(im.name):im for im in m.images}
        calibrations={wod.CameraName.Name.Name(c.name):c for c in m.context.camera_calibrations}
        t=max(imgs[n].pose_timestamp for n in CAMS)
        latest=max((imgs[n] for n in CAMS),key=lambda im:im.pose_timestamp)
        if i==0:
            base=mat(m.pose)
            t0=t
            continue
        raw=(ROOT/'full'/f'raw{i:03d}.json').read_bytes()
        packet=json.loads(raw)
        packets.update(raw)
        need(packet['projection']=='full-height-v2' and packet['raw']==i and packet['source']==SOURCE,'packet')
        s=packet['state']
        if i>RANGE.start:
            keys['sample_interval_ms'].append((t-last)*1e3)
        last=t
        keys['stamp_error_us'].append(1e6*max(abs(t-s['current_timestamp']),
            abs((t-t0)-s['timestamp']),abs((t-t0)-s['relative_timestamp']),
            abs(t-packet['decision_lag_s']-m.timestamp_micros/1e6)))
        keys['pose_lag_from_scan_start_ms'].append((t-m.timestamp_micros/1e6)*1e3)
        keys['clock_span_ms'].append(1e3*(t-min(imgs[n].pose_timestamp for n in CAMS)))
        keys['last_readout_minus_policy_pose_ms'].append(1e3*(max(imgs[n].camera_readout_done_time for n in CAMS)-t))
        local=np.eye(4)
        local[:3,3]=s['ego_pos']
        local[:3,:3]=Rotation.from_euler('XYZ',s['ego_rot']).as_matrix()
        ego=base@local
        keys['ego_transform_max_abs'].append(abs(ego-mat(latest.pose)).max())
        obj=next(o for o in m.laser_labels if o.id==PED and o.type==2)
        world=mat(m.pose)@center(obj.box)
        p_ego=np.linalg.solve(ego,world)
        row={'raw':i}
        for name in CAMS:
            cam,cal=imgs[name],calibrations[name]
            blob=(ROOT/'full'/f'raw{i:03d}_{name}.png').read_bytes()
            need(hashlib.sha256(blob).hexdigest()==packet['rgb'][name] and
                struct.unpack('>II',blob[16:24])==(1600,900),'integrity')
            age=t-cam.pose_timestamp
            need(0<=age<.05 and cam.camera_trigger_time<cam.pose_timestamp<cam.camera_readout_done_time,'camera time')
            cap=caps[name]
            cap['age_ms'].append(age*1000)
            keys['age_error_us'].append(abs(age-packet['age_s'][name])*1e6)
            p=s['cam_params'][name]
            k=np.asarray(p['K'])
            ext=np.asarray(p['ego2camera'])
            old,dist,ref=camera_k(cal)
            keys['intrinsic_max_abs_px'].append(abs(ref-k).max())
            # Recover the original mount from the packet without using the input builder.
            pose=np.linalg.solve(mat(cam.pose),ego @ np.linalg.inv(ext))
            mount=pose[:,[2,0,1,3]]*np.array([1,-1,-1,1])
            delta=np.linalg.solve(mat(cal.extrinsic),mount)
            keys['mount_error_m'].append(np.linalg.norm(delta[:3,3]))
            keys['mount_rotation_error_rad'].append(Rotation.from_matrix(delta[:3,:3]).magnitude())
            keys['rotation_orthogonality_max_abs'].append(abs(ext[:3,:3].T@ext[:3,:3]-np.eye(3)).max())
            need(abs(np.linalg.det(ext[:3,:3])-1)<1e-8,'orientation')
            cap['mount_yaw_deg'].append(np.rad2deg(np.arctan2(mount[1,0],mount[0,0])))
            cam_point=ext[:3]@p_ego
            uv=project(k,cam_point)
            origin_uv=project(ref,optical_reference(cal,mat(cam.pose),world))
            keys['projection_path_error_px'].append(np.linalg.norm(uv-origin_uv))
            keys['float32_projection_drift_px'].append(np.linalg.norm(uv-project(k.astype('f'),ext[:3].astype('f')@p_ego.astype('f'))))
            in_canvas=bool((uv >= 0).all() and (uv < [1600,900]).all())
            # Full canvas may contain black border pixels. Verify against actual sensor support.
            if in_canvas:
                src_xy=cv2.projectPoints(cam_point,np.zeros(3),np.zeros(3),old,dist)[0].reshape(2)
                in_canvas=bool((src_xy>=0).all() and (src_xy<[cal.width,cal.height]).all())
            labels=[lab.box for g in m.camera_labels if g.name==cam.name for lab in g.labels
                    if lab.type==2 and lab.association.laser_object_id==PED]
            need(len(labels)<=1,'duplicate association')
            cap['in_view'].append(int(in_canvas))
            cap['linked_label'].append(int(bool(labels)))
            if not labels:
                continue
            b=labels[0]
            src2=np.array([b.center_x,b.center_y])
            measured=cv2.undistortPoints(src2.reshape(1,1,2),old,dist,P=ref).reshape(2)
            cap['center_gap_px'].append(np.linalg.norm(uv-measured))
            cap['dx_px'].append(uv[0]-measured[0])
            cap['dy_px'].append(uv[1]-measured[1])
            inside=bool(in_canvas and (abs(src_xy-src2)<=[b.length/2,b.width/2]).all())
            cap['inside'].append(int(inside))
            need(name=="FRONT", "unexpected linked camera")
            p_lidar=np.linalg.solve(LIDAR,p_ego.astype('f'))
            for model,(scale,cropped,width,height) in MODELS.items():
                # compare image resampling (pixel centers) against launcher intrinsics scaling.
                factors=np.array([0,cropped])
                image_uv=(uv+.5)*scale-.5-factors
                Knet=k.astype('f')
                Knet[:2]*=scale
                Knet[1,2]-=cropped
                if model=='ST-P3':
                    c2l=np.linalg.inv(LIDAR)@np.linalg.inv(ext.astype('f'))
                    model_uv=project(Knet,np.linalg.solve(c2l,p_lidar)[:3])
                    for history in (5,10):
                        if i-history in previous:
                            old_point,old_uv=previous[i-history]
                            reused=project(Knet,ext[:3]@old_point)
                            models[model]['historical_mount_reuse_shift_px'].append(np.linalg.norm(reused-old_uv))
                    previous[i]=(p_ego.copy(),project(Knet,cam_point))
                else:
                    point=Knet@ext[:3].astype('f')@LIDAR@p_lidar
                    model_uv=point[:2]/point[2]
                models[model]['image_vs_K_resampling_shift_px'].append(np.linalg.norm(model_uv-image_uv))
                models[model]['inside_canvas'].append(int(((image_uv>=0)&(image_uv<[width,height])).all()))
                models[model]['geometry_vs_label_center_px'].append(np.linalg.norm(model_uv-((measured+.5)*scale-.5-factors)))
            row[name]=dict(box_uv=measured.round(3).tolist(),projected_uv=uv.round(3).tolist(),inside=inside)
            if obj.most_visible_camera_name==name and obj.HasField('camera_synced_box'):
                synced=np.linalg.solve(ego,mat(m.pose)@center(obj.camera_synced_box))
                sync_uv=project(k,ext[:3]@synced)
                cap['synced_center_gap_px'].append(np.linalg.norm(sync_uv-measured))
        trace.append(row)
    n=len(RANGE)
    tol={'intrinsic_max_abs_px':1e-7,'mount_error_m':1e-7,'mount_rotation_error_rad':1e-7,
         'ego_transform_max_abs':1e-7,'rotation_orthogonality_max_abs':1e-7,'projection_path_error_px':1e-6,
         'float32_projection_drift_px':.005,'stamp_error_us':1.,'age_error_us':1.}
    passed=all(max(keys[k])<v for k,v in tol.items())
    return dict(scene=CTX,target=PED,source_sha256=SOURCE,packet_manifest_sha256=packets.hexdigest(),
        packet='full-height-v2',frames=n,checked_png=n*3,canvas=[1600,900],
        camera_geometry_ok=passed,thresholds=tol,checks={k:summary(v) for k,v in keys.items()},
        by_camera={c:{k:sum(v) if k in ('inside','in_view','linked_label') else summary(v)
                     for k,v in d.items()} for c,d in caps.items()},
        explanation=['ego at latest camera pose timestamp, no image availability assumption',
          'Frame.pose transforms the laser box to world, not a pose at timestamp_micros',
          'measured center = independently undistorted associated camera label center',
          'synced variant uses camera_synced_box and the same rigid exposure pose',
          'inside = 3D center projects into linked 2D box, not model detection or pixel visibility'],
        model_geometry={n:dict(geometry='analytical front projection only, launcher fcf47b39',
           format_scale_crop_width_height=MODELS[n],**{k:sum(v) if k=='inside_canvas' else summary(v)
           for k,v in values.items()}) for n,values in models.items()},
        per_frame=trace)


if __name__=='__main__':
    result=audit()
    (ROOT/'calibration.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_frame','explanation')}))
    if not result['camera_geometry_ok']:
        raise SystemExit('camera geometry failed')
