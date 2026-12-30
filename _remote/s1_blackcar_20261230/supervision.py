"""CPU-only audit of the B6 supervision at the right-side sedan, scene 065.
Run with hyporender-cpu/bin/python -IB supervision.py [--write].
No renderer, optimizer, model loads, executable deserialization or cache writes.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
if not __debug__:
    raise RuntimeError('Assertions required')
from pathlib import Path
from itertools import product
import argparse, hashlib, json, pickletools, re, shutil, zipfile
from collections import Counter
from PIL import Image
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
HERE=Path(__file__).resolve().parent
R=HERE.parent
W=Path('/root/autodl-tmp/_wsjob')
J=W/'s1_vehicle_b6_20261229'
F=J/'U05/job/formal_R'
C=W/'s1_h35_20261227/coord'
D=C/'D/runtime'
I=D/'inputs'
MV=W/'s1_multiview_a9_20261204'
H=W/'hugsim_alignment_20261206'
N=W/'s1_d_hires_20261227/rgb'
JPG=W/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065/images'
CAM=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
RAWS=(78,79,80)
TRAIN=[i for i in range(199) if i%5!=4]
ACTOR=4
TRACK='FDoqPvKui7wiOzIdTqqYiw'
shape=(320,480)
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def count(m):
    return int(np.count_nonzero(m))
def box(m):
    return list(cv2.boundingRect(m.astype('uint8')))
def erode(m,n=2,pad=1):
    return cv2.erode(m.astype('uint8'),np.ones((2*n+1,2*n+1),'uint8'),
                     borderType=cv2.BORDER_CONSTANT,borderValue=pad)>0
def hist(m):
    k,n=np.unique(m,return_counts=True)
    return {str(int(x)):int(y) for x,y in zip(k,n)}
def overlap(left,right):
    return {'lhs_px':count(left),'rhs_px':count(right),'common_px':count(left&right),
            'left_only_px':count(left&~right),'right_only_px':count(right&~left),
            'iou':round(count(left&right)/max(1,count(left|right)),6)}
def pil(p):
    with Image.open(p) as f:
        return np.array(f)
cfg=read(D/'config_C.json')
actors=cfg['dynamic_actor_ids']
scale=float(np.linalg.norm(np.loadtxt(I/'transform_matrix.txt')[:3,0]))
roster=read(D/'evidence/actor_roster.json')
mapping={v:int(k) for k,v in roster.items()}
frames=read(MV/'data/frames.json')
views={(x['raw'],x['camera']):x for x in read(Path(cfg['front3_views']))}
old={(x['raw'],x['camera']):x for x in read(MV/'data/views.json')}
cal=read(MV/'data/calibration.json')
rgb=read(N/'manifest.json')
dz=read(C/'scene/offsets.json')['dz_m']
road=read(R/'s1_side_audit_20261225/records/road.json')
median=read(C/'targets/records/targets.json')
observations={(i,c):{r[0]:r[1:] for r in rows} for i,c,rows in read(R/'s1_vehicle_guarded_20261230/observations.json')['views']}
corner=np.array(list(product([-1,1],repeat=3)))

def world(frame,obj):
    t=np.array(frame['T_world_from_ego'])
    a=obj['heading_vehicle']; c,s=np.cos(a),np.sin(a)
    return t[:3,:3]@np.array([[c,-s,0],[s,c,0],[0,0,1.]]),t[:3,:3]@obj['center_vehicle']+t[:3,3]

def project_boxes(i,cam):
    # Recompute source projection from exported Waymo laser boxes before any semantic filtering.
    f=frames[i]; nxt=frames[i+1]; lookup={x['track_id']:x for x in nxt['objects']}
    row=old[i,cam]; T=np.linalg.inv(row['T_world_from_camera']); k=np.array(row['K'])
    u=np.clip((row['timestamp_s']-f['timestamp_us']*1e-6)/((nxt['timestamp_us']-f['timestamp_us'])*1e-6),0,1)
    out=np.zeros(shape,'uint8'); a3=np.zeros_like(out); layers=np.zeros(shape,'int16')
    for obj in f['objects']:
        name=obj['track_id']; r,c=world(f,obj)
        if name in lookup:
            r1,c1=world(nxt,lookup[name])
            r=Slerp([0,1],Rotation.from_matrix(np.stack([r,r1])))([u]).as_matrix()[0]
            c=(1-u)*c+u*c1
        x=(corner*(np.array(obj['dimensions'])/2+.25))@r.T+c
        xyz=x@T[:3,:3].T+T[:3,3]
        points=list(xyz[xyz[:,2]>.2])
        for h in range(8):
            for bit in (1,2,4):
                j=h^bit
                if j<h:continue
                a,b=xyz[h],xyz[j]
                if (a[2]>.2)!=(b[2]>.2):
                    points.append(a+(.2-a[2])/(b[2]-a[2])*(b-a))
        if len(points)<3:continue
        p=np.array(points)@k.T
        uv=np.clip(p[:,:2]/p[:,2:],-20000,20000).astype('float32')
        poly=cv2.convexHull(uv).astype('int32')
        mask=cv2.fillConvexPoly(np.zeros_like(out),poly,1)
        layers+=mask
        out[mask>0]=mapping.get(name,255)
        if name==TRACK:a3=mask
    return out,dict(next_raw=i+1,interpolation_weight=round(float(u),8),a3_padded_hull_px=count(a3),
                    a3_overlap_any_px=count((a3>0)&(layers>1)),a3_overwritten_px=count((a3>0)&(out!=4)))

def cache_keys():
    # Parse only the ZIP directory and literal storage references. No pickle execution.
    with zipfile.ZipFile(F/'training_confidence.pt') as z:
        ops=list(pickletools.genops(z.read('training_confidence/data.pkl')))
    ids=[(i,v) for i,(op,v,_) in enumerate(ops) if op.name=='BINUNICODE'
         and re.fullmatch(r'\d{3}/CAM_FRONT(_LEFT|_RIGHT)?',v)]
    assert len(ids)==480 and {v for _,v in ids}=={f'{i:03}/{c}' for i in TRAIN for c in CAM}
    keys={}
    for (b,k),(e,_) in zip(ids,ids[1:]+[(len(ops),'')]):
        keys[k]=[v for op,v,_ in ops[b:e] if op.name=='BINUNICODE' and v.isdigit()]
        assert len(keys[k])==3
    return keys
cache=cache_keys()
def check_training(i,c,labels,depth):
    key=f'{i:03}/{c}'
    if i not in TRAIN:
        assert key not in cache and (i,c) not in observations
        return {'present':False}
    with zipfile.ZipFile(F/'training_confidence.pt') as z:
        owner,geo,measured=[np.frombuffer(z.read('training_confidence/data/'+k),dtype=t).reshape(shape)
                            for k,t in zip(cache[key],('<f4','<f4','?'))]
    assert np.isfinite(geo).all()
    target=np.zeros(shape,'f')
    for a in [0]+actors:
        m=(labels==a).astype('f')
        target+=m*(.25+.75*cv2.boxFilter(m,cv2.CV_32F,(5,5),normalize=False,borderType=cv2.BORDER_CONSTANT)/25)
    err=float(np.max(abs(owner-target)))
    bad=count(measured!=((depth>.5*scale)&(depth<80*scale)))
    assert err<2e-7 and bad==0,(key,err,bad)
    assert observations[i,c]['a3'][:2]==[count(labels==4),count(erode(labels==4))]
    return dict(present=True,owner_max_abs=err,measured_depth_disagreement_px=bad,
                identity_counts_match_frozen_inventory=True,storage_keys=cache[key])

def physical(i,cam):
    row=views[i,cam]; src=old[i,cam]; name=f'{i:03}_{cam}'
    for k in ('instance','depth','semantic','valid','image'):
        assert sha(Path(row[k]))==row['input_sha256'][k],(name,k)
    assert Path(row['instance'])==MV/'data/masks'/(name+'.png')
    assert Path(row['semantic'])==H/'data/hugsim/semantics'/cam/f'{i:06}.npy'
    assert sha(H/'data/hugsim/images'/cam/f'{i:06}.png')==row['input_sha256']['image']
    shifted=np.array(src['T_world_from_camera']);shifted[2,3]+=dz[i]
    np.testing.assert_allclose(shifted,row['T_source_world_from_camera'],rtol=0,atol=1e-10)
    x=cal[cam]; assert x['K']==row['K']==src['K']
    k=np.array(row['K']); dist=np.array(x['source_distortion']); rawK=np.diag([4.,4.,1.])@k
    mx,my=cv2.initUndistortRectifyMap(rawK,dist,None,np.diag([2.,2.,1.])@k,(960,640),cv2.CV_32FC1)
    high=(mx>=0)&(my>=0)&(mx<1919)&(my<1279)
    valid=pil(row['valid'])>0
    assert np.array_equal(high[::2,::2],valid)
    native=cv2.imread(str(JPG/f'{i:03}_{CAM.index(cam)}.jpg'))
    assert native.shape==(1280,1920,3)
    rect=cv2.remap(native,mx,my,cv2.INTER_LINEAR)
    assert np.array_equal(rect[::2,::2],cv2.imread(row['image']))
    key=('train' if i in TRAIN else 'holdout')+'/physical/'+name+'.u8'
    assert sha(N/key)==rgb[key]==hashlib.sha256(rect[:,:,::-1].tobytes()).hexdigest()
    inst=pil(row['instance']);sem=np.load(row['semantic'],allow_pickle=False)
    boxes,trace=project_boxes(i,cam)
    trace.update(mismatch_all_px=count(inst!=boxes),mismatch_a3_px=count((inst==4)!=(boxes==4)))
    assert trace['mismatch_a3_px']==0, (i,cam,trace)
    with np.load(row['depth'],allow_pickle=False) as z:depth=z['depth']
    valid&=(np.isin(inst,actors)&np.isin(sem,[13,14,15,16,17,18]))|((inst==0)&(sem<=10))
    labels=np.where(valid,inst,255).astype('uint8')
    ref=labels==4
    trace.update(instance_sha=row['input_sha256']['instance'],semantic_sha=row['input_sha256']['semantic'],
                 exposure_ms=row['exposure_offset_ms'],rgb_cache_key=key,projected_px=count(inst==4),
                 semantic_in_projected_box=hist(sem[inst==4]),vehicle_intersection_px=count(ref),
                 rectification_480_even_grid_exact=True,physical_rgb960_exact=True,pose_dz_m=dz[i])
    return labels,ref,inst,sem,np.where(valid,depth*scale,0),high,native,rect,trace

def summary(i,cam,labels,md,depth):
    own=labels==4;core=erode(own);static=labels==0
    measured=(depth>.5*scale)&(depth<80*scale)
    return dict(train=i in TRAIN,actual_optimizer_draws=counts[i,cam],a3_label_px=count(own),
                a3_bbox_xywh=box(own),a3_identity_core_px=count(core),identity_eligible=count(core)>=8,
                dynamic_union_px=count(md),static_label_px=count(static),ignored_label_px=count(labels==255),
                a3_outside_dynamic_px=count(own&~md),dynamic_in_label0_px=count(static&md),
                a3_depth_positive_px=count(own&(depth>0)),a3_measured_px=count(own&measured),
                a3_core_measured_px=count(core&measured),static_geometry_px=count(erode(static)&measured),
                confidence=check_training(i,cam,labels,depth))

def lidar_front(i,k):
    # Independent diagnostic. Original returns inside the annotated box and first depth in pixel.
    x=np.fromfile(I/f'velodyne/0065{i:03}.bin',dtype='<f4').reshape(-1,6)[:,:3].astype('d')
    obj=next(z for z in frames[i]['objects'] if z['track_id']==TRACK)
    q=x-obj['center_vehicle'];a=obj['heading_vehicle'];c,s=np.cos(a),np.sin(a)
    local=q@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    own=(abs(local)<=np.array(obj['dimensions'])/2).all(1)
    rows=(I/f'calib/0065{i:03}.txt').read_text().splitlines()
    mat={n:np.fromstring(d,sep=' ') for n,d in (v.split(':',1) for v in rows if ':' in v)}
    tr=mat['Tr_velo_to_cam_0'].reshape(3,4)
    kk=mat['P0'].reshape(3,4)[:,:3].copy();kk[:2]/=4
    np.testing.assert_allclose(kk,k,atol=.0001,rtol=0)
    pc=x@tr[:,:3].T+tr[:,3]
    z=pc[:,2]; uv=(pc@kk.T)[:,:2]/np.maximum(z[:,None],1e-8)
    inside=(z>.5)&(z<80)&(uv[:,0]>=0)&(uv[:,0]<480)&(uv[:,1]>=0)&(uv[:,1]<320)
    ix=np.flatnonzero(inside);a=uv[ix].astype('i')
    flat=a[:,0]+480*a[:,1]
    order=np.lexsort((z[ix],flat))
    chosen=order[np.r_[True,np.diff(flat[order])!=0]]
    visible=np.zeros(shape,bool)
    visible.flat[flat[chosen]]=own[ix[chosen]]
    assigned=np.zeros(shape,'f')
    assigned.flat[flat]=z[ix]*scale
    return visible,assigned,int(own.sum())

def front(i):
    cam=CAM[0]
    _,proxy,_,_,_,_,image,rect,trace=physical(i,cam)
    key=f'0065{i:03}.png'
    p=I/'mask/mask_0/Annotations'/key
    q=I/'dynamic_masks/dynamic_mask_0'/key
    original=pil(p);binary=pil(q)>0
    assert original.shape==(1280,1920) and binary.shape==shape and not (I/'dynamic_masks/shadow_mask_0'/key).exists()
    assert np.array_equal(image,cv2.imread(str(I/'image/image_0'/key)))
    lab=cv2.resize(original.astype('f'),(480,320),interpolation=cv2.INTER_NEAREST)
    with Image.open(q) as f:
        md=np.array(f.convert('L').resize((480,320),Image.Resampling.NEAREST))>0
    assert np.array_equal(lab,original[::4,::4]) and np.array_equal(md,binary)
    with np.load(D/f'cache/camera_{i:03}.npz',allow_pickle=False) as f:
        assert f['raw']==i and np.array_equal(lab,f['labels'])
        depth=f['depth'][0]; low=f['gt'].transpose(1,2,0)
        support,assigned,n=lidar_front(i,f['k'])
    rgb480=cv2.resize(image[:,:,::-1].astype('d')/255,(480,320)).astype('f')
    rgb_err=float(np.max(abs(rgb480-low)))
    assert rgb_err<1e-6,(i,rgb_err)
    rgbkey=f'train/legacy_front/{i:03}.u16'
    if i in TRAIN:
        pix=image[:,:,::-1].astype('<u2')
        sums=pix[::2,::2]+pix[::2,1::2]+pix[1::2,::2]+pix[1::2,1::2]
        assert sha(N/rgbkey)==rgb[rgbkey]==hashlib.sha256(sums.tobytes()).hexdigest()
    else:
        assert rgbkey not in rgb
    known=(depth>.5*scale)&(depth<80*scale)
    data=summary(i,cam,lab,md,depth)
    own=lab==4
    vehicle=(original==4).reshape(320,4,480,4).transpose(0,2,1,3)
    data.update(physical_diagnostic=trace,legacy_instances=str(p.resolve()),legacy_dynamic=str(q.resolve()),
                input_mask_sha=sha(p),binary_sha=sha(q),legacy_1920_px=count(original==4),
                legacy_1920_bbox_xywh=box(original==4),legacy_partially_filled_4x4_blocks=count(vehicle.any((2,3))&~vehicle.all((2,3))),
                binary_input_480_px=count(binary),
                training_union_xor_binary_px=count((lab>0)!=md),
                a3_disagreement_if_PIL_resized=count(own!=(original[2::4,2::4]==4)),
                camera_cache_labels_different_px=0,camera_cache_rgb_max_abs=rgb_err,
                camera_cache_depth_assignment_mismatch=count((depth!=assigned)&known),
                a3_dynamic_960_px=count(own&md)*4,legacy_rgb960_cache_key=rgbkey if i in TRAIN else None)
    # The legacy RGB sample centre at (4u+1.5,4v+1.5) is (u+.375,v+.375) in the scaled K.
    k=np.array(cal[cam]['K']);dist=np.array(cal[cam]['source_distortion'])
    grid=np.indices(shape,dtype='f')[::-1].transpose(1,2,0).copy()
    uv=cv2.undistortPoints((grid+.375).reshape(-1,1,2),k,dist,P=k).reshape(*shape,2)
    ok=(uv[:,:,0]>=0)&(uv[:,:,0]<479)&(uv[:,:,1]>=0)&(uv[:,:,1]<319)
    def aligned(mask):
        return (cv2.remap(mask.astype('uint8'),uv,None,cv2.INTER_NEAREST)>0)&ok
    ref=aligned(proxy); inner=aligned(erode(proxy,3,0)); missed=inner&~md
    rawrect=rect[::2,::2,::-1].astype('f');gt=low*255
    corrected=cv2.remap(rawrect,uv,None,cv2.INTER_LINEAR)
    static=erode(lab==0)&known
    data['front_crossgrid']=dict(raw_unaligned_comparison=overlap(proxy,own),aligned_comparison=overlap(ref,own),
        mean_abs_rgb_unaligned_255=float(abs(gt[ok]-rawrect[ok]).mean()),
        mean_abs_rgb_aligned_255=float(abs(gt[ok]-corrected[ok]).mean()),
        semantic_inner_px=count(inner),inner_missed_dynamic_px=count(missed),
        inner_missed_bbox_xywh=box(missed),inner_wrong_nonzero_id_px=count(inner&md&~own),
        inner_as_static_rgb_px=count(inner&(lab==0)),inner_as_static_depth_px=count(inner&static))
    data['front_lidar']=dict(returns_inside_a3_box=n,nearest_occupied_px=count(support),
        labeled_a3_px=count(support&own),dynamic_px=count(support&md),
        label0_px=count(support&(lab==0)),static_geometry_px=count(support&static),
        identity_core_px=count(support&erode(own)),label_histogram=hist(lab[support]),
        dropped_bbox_xywh=box(support&~md))
    path=D/f'cache/road_target_{i:03}.npz'
    assert path.exists()==(i in TRAIN)
    if i in TRAIN:
        with np.load(path,allow_pickle=False) as f:
            x,y=f['xy'].T
            vis=f['visible'].astype(bool);hidden=f['hidden'].astype(bool)
            data['road']=dict(total=len(x),visible_color=count(vis),hidden_geometry=count(hidden),
                              visible_on_label4=count(vis&own[y,x]),hidden_on_label4=count(hidden&own[y,x]),
                              visible_in_proxy_interior=count(vis&inner[y,x]),hidden_in_proxy_interior=count(hidden&inner[y,x]))
    return data

def side(i):
    cam=CAM[2]
    lab,ref,inst,sem,depth,high,_,_,trace=physical(i,cam)
    data=summary(i,cam,lab,np.isin(lab,actors),depth)
    data.update(box_projection=trace,a3_dynamic_960_px=count(ref.repeat(2,0).repeat(2,1)&high),
                box_excluded_255=count((inst==4)&(lab==255)),a3_road_semantic_px=count((inst==4)&(sem==0)))
    key=f'{i:03}_{cam}.npy'
    assert (key in road['masks'])==(key in median['rows'])==(i in TRAIN)
    if i in TRAIN:
        p=Path(road['folder'])/key; q=Path(median['folder'])/key
        assert sha(p)==road['masks'][key] and sha(q)==median['rows'][key]['sha']
        add=np.unpackbits(np.load(p,allow_pickle=False)).reshape(shape)>0
        target=np.load(q,allow_pickle=False)[:,0].astype(int)
        assert (lab[add]==255).all() and (sem[add]==0).all() and add.flat[target].all()
        data['road']=dict(static_color_only_or_geometry_px=count(add),inside_a3_box_px=count(add&(inst==4)),
            a3_positive_overlap_px=count(add&ref),median_and_surface_px=len(target),
            median_inside_a3_box_px=count(inst.flat[target]==4))
    return data

def logs():
    counts=Counter()
    p=read(F/'loaded_protocol.json')
    assert p['train_raws']==TRAIN and p['validation_raws']==list(range(4,199,5))
    assert (p['train_views'],p['validation_views'])==(480,117)
    paths=[F,F.parent/'formal_SH',J/'scale_z/10000/run']
    cuts=[]
    total=0
    for root in paths:
        assert (root/'finished.json').is_file()
        done=read(root/'finished.json')
        assert not done['counters']['smoke']
        with (root/'steps.jsonl').open('rb') as f:
            for line in f:
                d=json.loads(line);n=d['step']
                assert n==total+1 and d['raw'] in TRAIN and d['camera_name'] in CAM
                assert d['stats']['rgb_width']==(960 if n>=500 else 480)
                if d['camera_name']==CAM[2] and d['raw'] in RAWS:
                    row=median['rows'][f"{d['raw']:03}_{CAM[2]}.npy"]
                    assert d['stats']['road_added_pixels']==count(np.unpackbits(np.load(Path(road['folder'])/f"{d['raw']:03}_{CAM[2]}.npy",allow_pickle=False)))
                    assert d['stats']['median_target']==row['n']
                total=n;counts[d['raw'],d['camera_name']]+=1
        assert done['step']==total
        cuts.append(dict(last=total,steps_sha=sha(root/'steps.jsonl')))
    assert total==10000 and len(counts)==480
    return counts,cuts
counts,cuts=logs()

def audit():
    assert sha(Path(cfg['front3_views']))==cfg['front3_views_sha256']
    assert roster['4']==read(H/'data/actor_mapping.json')['owner_to_track']['4']==TRACK
    assert actors.index(4)==2 and cfg['editable_arm']=='G1'
    assert read(F/'confidence_receipt.json')['heldout_frames_used']==0
    assert all(views[i,c]['train']==(i in TRAIN) for i in RAWS for c in CAM)
    assert sha(R/'s1_side_audit_20261225/records/road.json')=='3bee64d96d9bea80b0a2ae3e5acff6d2fba75964363cb73ab95b5b9d77b50ddb'
    assert sha(C/'targets/records/targets.json')=='e33fb6ee89ed627513bd8f5a42ec5c76ef6b3cc106bd284457437362e197e9d9'
    records=[]
    for i in RAWS:
        frame=frames[i]
        obs=read(C/f'scene/observations/observations/{i:03}.json')
        b=next(b for b in obs['boxes'] if b['track']==TRACK)
        t=next(t for t in frame['objects'] if t['track_id']==TRACK)
        _,pos=world(frame,t);pos[2]+=dz[i]
        assert obs['timestamp_micros']==frame['timestamp_us']
        drift=float(np.linalg.norm(pos-np.array(b['world_from_actor']).reshape(4,4)[:3,3]))
        assert drift<.001,(i,drift)
        records.append(dict(raw=i,train=i in TRAIN,a3_world_center_error_m=drift,front=front(i),front_right=side(i)))
    refs=[
        (MV/'code/prepare_views.py','27-53','laser_labels, native JPEG, Brown rectification and camera pose'),
        (MV/'code/prepare_masks.py','27-40','Exposure interpolation, 25 cm padded convex hull, later boxes overwrite earlier labels'),
        (MV/'code/prepare_lidar.py','21-37','Static-only depth excludes returns in every laser box enlarged by 20 cm'),
        (H/'code/prepare_semantics.py','12-20','Frozen SegFormer B5, Cityscapes train IDs, rectified 480 inputs'),
        (D/'engine/scene/waymo_loader2.py','386-424,571-588','Legacy front source and split'),
        (D/'code/compact_io.py','4-18','Legacy ID nearest resize, linear RGB resize'),
        (D/'engine/utils/camera_utils.py','77-83,115-134','Last projected depth sample per pixel'),
        (D/'engine/utils/paper_masks.py','12-42','Separate binary mask optionally unions shadow, no such sidecar for these three frames'),
        (D/'base_code/front3_data.py','63-132','Keep legacy front. Sides require semantic and tracked box agreement or supported static background'),
        (D/'base_code/editable_models.py','29-78,91-118','TrackBank uses all 199 exogenous box poses, training-only residuals, interpolation at side exposures'),
        (D/'base_code/confidence.py','40-62,71-102,139-151','5x5 owner confidence, nearest training neighbors, occluded depth excluded from agreement and update visibility'),
        (D/'base_code/pair_losses.py','39-86','Dynamic union G1 and 5x5 eroded actor ID core with at least eight pixels'),
        (D/'engine/utils/hybrid30k_losses.py','139-167','Opacity MSE and component weights'),
        (D/'base_code/ablation_models.py','61-93,96-138,141-151','Static geometry excludes label boundaries. Per-actor outside-box penalty. Confidence-weighted static RGB'),
        (D/'code/train.py','144-193','Sample train cameras. Ramped identity, static geometry, body, deletion and shadow losses'),
        (R/'s1_vehicle_timing_20261229/early/early_rgb.py','13-17,49-105','Switch RGB at update 500. Retain the 480 geometry and mask grid'),
        (R/'s1_d_hires_20261227/native_rgb.py','33-80,120-152','Physical grid remap, legacy RGB 2x2 sums, training access guard'),
        (R/'s1_d_hires_20261227/dual.py','13-15,54-121','2x mask repeat, optical validity, direct static and environment gradients'),
        (D/'code/road_support.py','28-55','Front static geometry includes hidden road. Color only on visible targets'),
        (R/'s1_side_audit_20261225/road_probe.py','15-35,59-60','Extra side-road mask requires semantic road, static LiDAR and dynamic veto'),
        (D/'code/median_depth.py','15-26,40-58','Right static depth subset of invalid side pixels carrying road-only evidence'),
        (D/'code/route.py','8-16','D routes median and support to static parameters'),
        (D/'code/surface_loss.py','95-126','D uses coverage, E adds free-space penalty')]
    return dict(status='PASS_RECONSTRUCTION',schema=1,scene='065',actor='a3',track=TRACK,
        owner_id=4,train_feature_channel=7,script=sha(__file__),runtime=str(D),job=str(J),
        input_receipt=read(MV/'data/receipt.json'),split=dict(formal_updates_audited=10000,train_raws=160,
        train_views=480,held_views=117,raw079_draws=sum(counts[79,c] for c in CAM),leg_logs=cuts),
        frames=records,logic=[
        'Raw 079 has no training RGB, identity, road target or optimizer draw. Its counts describe a diagnostic reconstruction only. The external 3D trajectory can still enter pose and exposure interpolation, notably at 078.',
        'CAM_FRONT uses historical unrectified RGB, ID PNG and a separate 480 binary dynamic union. The physical front instance and semantic intersection is only an independent diagnostic.',
        'CAM_FRONT_RIGHT uses rectified images. Actor ID 4 requires valid projection and semantic IDs 13 through 18. Static requires instance 0 and semantic 0 through 10. Remaining pixels are 255 and excluded from ordinary RGB, ID, union and depth targets. They may receive explicitly vetted road-only gradients.',
        'RGB weights are 1 global, 5 dynamic, 1 static, 5 sky. At 500 RGB switches to 960x640. Labels and geometry stay 480x320. Dynamic RGB uses the visible union. Static RGB gradients use owner-weighted label 0, plus explicit road support.',
        'Visible union opacity MSE weight 100. Identity uses mean negative log of the actor contribution in an eroded core, weight 0.1 ramping to step 2000. Sparse inverse-depth weight 0.1 with decay. Additional static depth requires eroded label 0 and a measurement in (0.5,80) m.',
        'Static body exclusion samples reliable vehicle interiors above the contact band every eight steps. Explicit front deletion consistency alternates actor IDs 10 and 21, never 4. Side road support has no direct actor-4 RGB labels.',
        'Nearest-return diagnostic uses raw measured points in the unexpanded 3D actor box. The trainer uses the original front pixel assignment, reproduced separately. Counts describe supervision eligibility, not per-pixel gradient magnitudes.',
        'The independent semantic proxy is eroded by 3 pixels before mapping to the legacy grid. Rectification and raw/processed image hashes are tested independently. Neither box nor semantic support is a manual pixel annotation.',
        'The earliest verified legacy instance source is its native 1920x1280 PNG. Its original segmentation generator is not established. No raw TFRecord scan or checkpoint load was performed.'],
        sources=[dict(file=str(p),lines=lines,sha256=sha(p),role=rule) for p,lines,rule in refs])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    for p in (Path('/'),D,HERE):
        assert shutil.disk_usage(p).free>10_000_000_000
    result=audit()
    data=(json.dumps(result,indent=1,sort_keys=True,allow_nan=False)+'\n').encode()
    if args.write:
        out=HERE/'supervision.json'
        if not out.exists():
            with out.open('xb') as f:f.write(data)
        assert out.read_bytes()==data
    print(result['status'],len(data),hashlib.sha256(data).hexdigest())
    for f in result['frames']:
        a=f['front'];r=f['front_right']
        print(f['raw'],a['actual_optimizer_draws'],r['actual_optimizer_draws'],a['a3_label_px'],
              a['a3_identity_core_px'],r['a3_label_px'],r['a3_identity_core_px'],a['front_lidar']['static_geometry_px'])

if __name__=='__main__': main()
