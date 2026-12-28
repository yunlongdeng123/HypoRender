"""Map-offset provenance for existing scene-065 reconstructions and simulation. Read-only, one CPU, no checkpoint access."""
import os,sys,json,struct,hashlib,gzip
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob');A=root.parent.parent
R=W/'s1_surface_20261226/D/runtime';P=R/'inputs'
H=W/'hugsim_alignment_20261206';G=H/'data/physics'
F=A/'scene065_consistency_20261221';U=W/F.name/'omni'
L=U/'runtime/vendor/drivestudio/datasets/waymo'
Y=W/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065'
J=W/'s1_nearfield_20261227/lidar'
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0,str(W/'streetworld_recam_20261212/eval/waymo_167'))
from waymo_open_dataset import dataset_pb2 as pb
from google.protobuf.json_format import MessageToDict
def run():
    track=G/'map_tracks.json.gz'
    assert sha(track)=='e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a'
    phys=json.loads(gzip.decompress(track.read_bytes()))
    rec=read(G/'receipt.json');cfg=read(R/'config_C.json')
    rows=read(cfg['front3_views']);plan=read(U/'plan.json')
    assert sha(cfg['front3_views'])==cfg['front3_views_sha256']
    views={(v['raw'],v['camera']):v for v in rows};cams=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
    ref={(v['raw'],v['camera']):v for v in plan['rows']}
    assert len(views)==len(ref)==597
    I0=np.linalg.inv(np.loadtxt(Y/'ego_pose/000.txt'))
    inst=read(Y/'instances/instances_info.json');idict={}
    for actor in inst.values():
        v=actor['frame_annotations']
        for i,a in zip(v['frame_idx'],v['obj_to_world']):
            idict[i,actor['id']]=np.array(a)
    axis=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]])
    h=hashlib.sha256();errs=defaultdict(list);offsets=[];Nmap=0;T=[];boxes=0
    def check(k,a,b):errs[k].append(float(np.max(abs(np.asarray(a)-np.asarray(b)))))
    with open(rec['record'],'rb') as f:
        for i in range(199):
            head=f.read(12);raw=f.read(struct.unpack('<Q',head[:8])[0]);h.update(head);h.update(raw);h.update(f.read(4))
            frame=pb.Frame.FromString(raw);fr=phys['frames'][i]
            assert frame.timestamp_micros==fr['timestamp_us']
            O=frame.map_pose_offset;off=np.array([O.x,O.y,O.z]);offsets.append(off)
            assert np.array_equal(fr['map_offset'],off)
            if i==0:
                assert phys['features']==[MessageToDict(v,preserving_proto_field_name=True) for v in frame.map_features]
                Nmap=len(frame.map_features)
            pose=np.array(frame.pose.transform).reshape(4,4);T.append(pose)
            x=np.loadtxt(P/f'pose/{65000+i:07}.txt');y=np.loadtxt(Y/f'ego_pose/{i:03}.txt')
            ob=read(Path(cfg['editable_observations'])/f'observations/{i:03}.json')
            check('S1_ego',x,pose);check('OmniRe_ego',y,pose);check('map_payload_ego',fr['ego'],pose)
            check('S1_observation_ego',np.array(ob['ego_world']).reshape(4,4),pose)
            true={l.id:pose[:3,:3]@np.array([l.box.center_x,l.box.center_y,l.box.center_z])+pose[:3,3] for l in frame.laser_labels}
            for b in fr['boxes']:check('map_payload_actor',b['xyz'],true[b['track_id']])
            for b in ob['boxes']:check('S1_actor',np.array(b['world_from_actor']).reshape(4,4)[:3,3],true[b['track']])
            for k,p in true.items():
                if (i,k) in idict:check('OmniRe_actor',idict[i,k][:3,3],p)
            for c in frame.images:
                if not 1<=c.name<=3:continue
                cam=cams[c.name-1];v=views[i,cam]
                exposure=np.array(c.pose.transform).reshape(4,4)
                ext=np.loadtxt(Y/f'extrinsics/{c.name-1}.txt')
                cal=next(k for k in frame.context.camera_calibrations if k.name==c.name)
                check('OmniRe_train_camera_extrinsic',ext,np.array(cal.extrinsic.transform).reshape(4,4))
                check('S1_exposure',v['T_world_from_ego_exposure'],exposure)
                check('S1_physical_camera',v['T_source_world_from_camera'],exposure@ext@axis)
                check('OmniRe_eval_camera',ref[i,cam]['T_omnire_from_camera'],I0@exposure@ext@axis)
            if not i%60:print('raw',i,flush=True)
        assert not f.read(1) and h.hexdigest()==rec['record_sha256']
    T=np.array(T);offsets=np.array(offsets)
    result={'raw_sha256':h.hexdigest(),'map_tracks_sha256':sha(track),'raws':len(T),'offset_nonzero':int(np.any(offsets!=0,axis=1).sum()),
            'offset_examples_xyz_m':{str(i):offsets[i].round(8).tolist() for i in [0,1,30,70,198]},'official_features_unchanged_raw0':Nmap,
            'vs_unadjusted_raw':{k:{'n':len(v),'max_abs':max(v)} for k,v in errs.items()},'points':{}}
    print('poses',result,flush=True)
    meta=read(J/'sweeps.json');index={v['raw']:v for v in meta['frames']}
    with (P/'points3d.ply').open('rb') as f:
        while f.readline().strip()!=b'end_header':pass
        p=np.fromfile(f,dtype=[('xyz','<f4',3),('nx','<f4',3),('rgb','u1',3),('t','<f4')])
    raws=np.rint((p['t']+1.98)/.02).astype(int)
    for i in [1,30,70,100,198]:
        sweep=J/f'top/{i:03}.npz';assert sha(sweep)==index[i]['sha']
        with np.load(sweep) as a:
            ok=a['r']>0;unit=a['unit'][ok].astype(float)
            unit/=np.linalg.norm(unit,axis=1,keepdims=True)
            ends=unit*a['r'][ok,None]+a['origin'][ok]+meta['anchor']
        top=cKDTree(ends)
        x=p['xyz'][raws==i].astype(float);s1dist=top.query(x,k=1)[0]
        # S1 combines sensors; use its own vehicle-frame scans as well as TOP.
        scan=np.fromfile(P/f'velodyne/{65000+i:07}.bin',dtype='f').reshape(-1,6)[:,:3]
        native=scan@T[i,:3,:3].T+T[i,:3,3]
        all_tree=cKDTree(native)
        sraw=all_tree.query(x,k=1)[0]
        so=all_tree.query(x-offsets[i],k=1)[0]
        cloud=np.fromfile(Y/f'lidar/{i:03}.bin',dtype='f').reshape(-1,14)
        q=cloud[cloud[:,13]==0,3:6].astype(float)
        y=q@T[i,:3,:3].T+T[i,:3,3]
        # Verify TOP row correspondence before reporting differences.
        match=top.query(y,k=1)[0]
        result['points'][str(i)]=dict(S1_static_raw_count=len(x),S1_nearest_source_all_sensors_max_m=float(sraw.max()),S1_all_sensors_within_1mm_raw=int((sraw<=.001).sum()),S1_all_sensors_within_1mm_map=int((so<=.001).sum()),S1_within_1mm_of_raw_TOP=int((s1dist<=.001).sum()),
            S1_nearest_raw_TOP_median_m=float(np.median(s1dist)),OmniRe_top_count=len(y),OmniRe_within_1mm_of_raw_TOP=int((match<=.001).sum()),
            OmniRe_nearest_raw_TOP_median_m=float(np.median(match)),OmniRe_nearest_raw_TOP_max_m=float(match.max()))
    print('points',result['points'],flush=True)
    codefiles=[R/'engine/scene/waymo_loader2.py',R/'base_code/front3_data.py',R/'base_code/editable_models.py',
               L/'waymo_preprocess.py',L/'waymo_sourceloader.py',L/'waymo_utils.py',F/'omni_map.py',
               H/'code/prepare_physics.py',H/'code/renderer_worker.py',A/'scene065_cut_20261219/world.py',A/'scene065_edit_20261213/gpu_backend.py',
               W/'scene065_cut_20261219/sensor/service.py']
    result['code_sha256']={p.name:sha(p) for p in codefiles}
    result['scope']=['S1 loader2:298-326,334,390,541,598-599 uses source-world PLY and unadjusted ego. PCA is one global similarity. front3_data.py and editable_models.py use unadjusted exposure poses and actor centers.',
       'OmniRe preprocess:337,466,507 uses frame.pose. Source loader:90-103,222-230,361-370,431-438 uses inverse first ego times raw ego or raw actor for all. Training camera is raw-frame rig. omni_map.py:29-44 uses raw exposure for evaluation. No network state or learned correction inferred.',
       'prepare_physics.py:44,60-70 stores official map features unchanged, raw poses/boxes and offset separately. Static endpoints/free rays already use +offset then subtract local origin. scene065_cut/world.py:73,81 adds it to raw ego and actors.',
       'scene065_edit/gpu_backend.py:28,74-93 uses raw070 constant only. scene065_cut/sensor/service.py:53-59,117-141 converts each frame back to the legacy model. Replace bridge when changing model coordinates.',
       'renderer_worker.py:45-53 explicitly subtracts interpolated offsets for actors and camera in the separate legacy HUGSIM alignment bridge. S1 PLY sample includes all sensors, TOP-only parity is partial by construction.',
       'For map point x and model trained on source+delta_i, map to T(x-offset_i+delta_i). With delta_i=offset_i use T(x). With only vertical adjustment keep the XY terms. Avoid stacking empirical and map offsets.']
    result['script_sha256']=sha(Path(__file__))
    (root/'map_usage.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run()
