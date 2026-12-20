"""Replay fixed scene-065 sensor history. No identity labels or future ego poses are read by the model."""
import argparse, hashlib, json, math, os, resource, time
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from model import V, WEIGHTS_SHA, build, sha
import parser_vendor as parser

J = V.parent.parent
FRONT = ('front','front_right','front_left')
L2E = np.array([[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,1.8],[0.,0.,0.,1.]])
M = np.linalg.inv(L2E) @ parser.FIXED_LIDAR_TOP_TO_EGO

def parse(row,variant,first,rear):
    ref = row['variants'][variant]
    ego = np.array(row['T_map_ego'])
    T = np.linalg.inv(first['T_map_ego']) @ ego
    cameras,imgs = {},{}
    h = hashlib.sha256()
    for name in FRONT:
        view = ref['views'][name]
        p = J/view['path']
        assert sha(p) == view['sha256'],p
        im = cv2.imread(str(p))
        a,b = 1600/im.shape[1],900/im.shape[0]
        im = cv2.resize(im,(1600,900),interpolation=cv2.INTER_LINEAR)
        assert hashlib.sha256(im).hexdigest() == view['bgr']
        h.update(im)
        imgs[name.upper()] = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        rig = row['rig'][name]
        K = np.array([[a,0,.5*a-.5],[0,b,.5*b-.5],[0,0,1.]]) @ rig['K']
        cameras[name.upper()] = dict(K=K,ego2camera=np.linalg.inv(rig['T_map_camera'])@ego)
    assert h.hexdigest() == ref['bgr']
    black = np.zeros((900,1600,3),np.uint8)
    for key,cam in rear.items():
        name = key[4:]
        imgs[name] = black
        r = cam['intrinsic']
        K = [[800/math.tan(r['fovx']/2),0,2*r['cx']],[0,450/math.tan(r['fovy']/2),2*r['cy']],[0,0,1]]
        cameras[name] = dict(K=K,ego2camera=np.asarray(cam['l2c'])@np.linalg.inv(parser.FIXED_LIDAR_TOP_TO_EGO))
    info = dict(cam_params=cameras,ego_rot=Rotation.from_matrix(T[:3,:3]).as_euler("XYZ"),
               ego_pos=T[:3,3],current_timestamp=(row['timestamp_us']-first['timestamp_us'])*1e-6,
               linear_velocity=T[:3,0]*row['speed'],angular_velocity=[0,0,row['yaw_rate']],
               accelerate=np.zeros(3),ego_steer=0.,command=2)
    sample = parser.parse_sparsedrive_obs(imgs,info)
    assert tuple(sample['img'].shape)==(6,3,256,704)
    assert all(torch.isfinite(val).all() for val in sample.values() if torch.is_tensor(val))
    # Check the projection against the common UniAD frame with independent point coordinates.
    points = np.array([[0.,10.,0.,1.],[3.,10.,0.,1.],[-3.,10.,0.,1.],[0.,30.,0.,1.]]).T
    errors=[]
    for i,name in enumerate(parser.CAMERA_ORDER[:3]):
        item=cameras[name]
        p=parser.IMAGE_AUG_MATRIX[:3,:3]@item['K']@item['ego2camera'][:3]@L2E@points
        q=sample['projection_mat'][i,:3].numpy() @ np.linalg.inv(M) @ points
        valid=p[2,:]>2
        if valid.any():
            errors.append(np.max(np.abs((p[:2]/p[2]-q[:2]/q[2])[:,valid])))
    assert max(errors)<.01, errors
    receipt=dict(raw=row['raw'],timestamp_s=info['current_timestamp'],bgr_sha256=h.hexdigest(),
                 image_tensor_sha256=hashlib.sha256(sample['img'].contiguous().numpy()).hexdigest(),
                 projection_check_px=float(max(errors)))
    return sample,receipt

def result(out):
    boxes=out['boxes_3d'].cpu().numpy().astype(float)
    tracks=[]
    ids=out['instance_ids'].cpu().tolist()
    assert len(boxes)==len(ids)==len(out['scores_3d'])==len(out['labels_3d'])
    for box,score,k,i in zip(boxes,out['scores_3d'],out['labels_3d'],ids):
        box[:3]=M[:3,:3]@box[:3]+M[:3,3]
        u=M[:2,:2]@[math.cos(box[6]),math.sin(box[6])]
        box[6]=math.atan2(u[1],u[0])
        if len(box)>=9:
            box[7:9]=M[:2,:2]@box[7:9]
        tracks.append(dict(box=box.tolist(),score=float(score),label=int(k),id=int(i)))
    plan=out['final_planning'].cpu().numpy()
    assert plan.shape==(6,2)
    return dict(plan=(plan@M[:2,:2].T + M[:2,3]).tolist(),tracks=tracks)

def dump(obj,path):
    path=V/path
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    os.replace(tmp,path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['check','cpu','gpu'])
    ap.add_argument('variant',choices=['actual','nine','clean','native'])
    ap.add_argument('--steps',type=int)
    args=ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    assert sha(V/'parser_vendor.py')=='fb027e9afa2f0c6f5925cf58c42df4df60a908002523da8dee5fc788ca3e871d'
    path=V.parent/'inputs.json'
    rows=json.loads(path.read_bytes())['frames']
    assert [r['raw'] for r in rows]==list(range(0,96,5))
    assert [r['raw'] for r in rows if r['variants']['actual']['bgr']!=r['variants']['nine']['bgr']]==[75]
    if args.variant=='nine':
        rows=rows[:16]
    rear=json.loads((J/'uniad/rear.json').read_bytes())['rear']
    inputs=[parse(rows[i],args.variant,rows[0],rear)[1] for i in [0,7,14,15]]
    record = dict(name='SparseDrive-S stage2',variant=args.variant,mode=args.mode,inputs_sha256=sha(path),
                  preflight=inputs,steps=[],complete=False)
    dump(record,'check_'+args.variant+'.json')
    if args.mode=='check':
        print(inputs)
        return
    device='cuda' if args.mode=='gpu' else 'cpu'
    if device=='cuda':
        assert torch.cuda.is_available()
    policy,count=build(device)
    record.update(n_finite_states=count,weights_sha256=WEIGHTS_SHA,torch=torch.__version__,
                  operators='grid_sample+SDPA' if device=='cpu' else 'native',lidar_to_common=M.tolist())
    name=args.mode+'_'+args.variant+('_'+str(args.steps) if args.steps is not None else '')+'.json'
    t=time.monotonic()
    with torch.inference_mode():
        for r in rows[:args.steps]:
            sample,row=parse(r,args.variant,rows[0],rear)
            batch={k:[v] if k=='img_metas' else v.to(device).unsqueeze(0) for k,v in sample.items()}
            output=policy.forward(batch.pop('img'),**batch)[0]['img_bbox']
            row.update(result(output))
            record['steps'].append(row)
            record.update(rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,wall_forward_s=time.monotonic()-t)
            dump(record,name)
            print(row['raw'],len(row['tracks']),row['plan'][0],record['rss_MiB'],round(record['wall_forward_s'],1))
    record['complete']=len(record['steps'])==len(rows)
    dump(record,name)
if __name__=='__main__':
    main()
