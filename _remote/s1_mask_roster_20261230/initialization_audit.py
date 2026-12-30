"""Read-only CPU check of the actual scene065 full-view B6 initializer.
Run taskset -c 4 hyporender-cpu/bin/python -IB initialization_audit.py [--write] [--gate].
Only --write creates initialization.json. A --gate run exits 2 on blocking findings.
No training, GPU, model loads or changes to the source tree.
"""
import os,sys,json,hashlib,math,io,shutil
from pathlib import Path
from collections import Counter,defaultdict
os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.nice(19-os.nice(0))
os.sched_setaffinity(0,{4})
sys.dont_write_bytecode=True
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
W=Path('/root/autodl-tmp/_wsjob')
F=W/'s1_vehicle_full_20261230'
R=F/'runtime'
DATA=R/'inputs'
JOB=F/'fit1/R'
SCENE=W/'s1_h35_20261227/coord/scene'
MV=W/'s1_multiview_a9_20261204/data'
FOCUS=W/'s1_mask_roster_20261230/laser'
def read(p):return json.loads(Path(p).read_bytes())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha(b):return hashlib.sha256(b).hexdigest()
cfg=read(R/'config_C.json')
roster={int(k):v for k,v in read(R/'evidence/actor_roster.json').items()}
act=cfg['dynamic_actor_ids']
D=np.dtype([('xyz','<f4',3),('normal','<f4',3),('rgb','u1',3),('time','<f4')])
HERE=Path(__file__).resolve().parent
TRAIN=[r for r in range(199) if r%5!=4]
FILE=HERE/'initialization.json'
CAM=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
def name(a):return f'a{a-1}' if a in act else f'other_owner_{a}'
def n(b):return int(np.count_nonzero(b))
def quant(a):
    return [round(float(k),6) for k in np.quantile(a,[0,.5,.95,1])] if len(a) else []
def check(test,why):
    if not test:raise ValueError(str(why))
def issue(code,severity,detail):return dict(code=code,severity=severity,detail=detail)


def ply(p):
    with p.open('rb') as f:
        h=f.read(512).split(b'end_header\n')[0]
    check(h.startswith(b'ply\nformat binary_little_endian 1.0\nelement vertex '),p)
    d=np.memmap(p,dtype=D,mode='r',offset=len(h)+11)
    check(len(d)>0 and len(d)==int(h.splitlines()[2].split()[2]),p)
    check(np.all(d['normal']==d['time'][:,None]) and np.isfinite(d['xyz']).all(),f'bad attributes {p}')
    t=d['time'].astype(float)
    raw=np.rint((t+1.98)/.02).astype(np.int16)
    check(np.isin(raw,TRAIN).all() and np.max(abs(raw*.02-1.98-t))<6e-8,f'bad source times {p}')
    return d['xyz'].astype(float),raw


def check_data():
    initial=read(F/'data_initial.json')
    verified=read(F/'data_verified.json')
    bound=read(F/'bound.json')
    p=read(JOB/'loaded_protocol.json')
    capture=read(JOB/'capture_box_initialization.json')
    road=read(JOB/'road_initialization_latest.json')
    selection=read(cfg['capture_box_receipt'])
    laser=read(FOCUS/'index.json')
    sources=read(SCENE/'sources.json')
    check(verified['status']=='PASS_CPU_DATA' and verified['initial_sha256']==digest(F/'data_initial.json'),'CPU receipt')
    check(read(JOB/'bound.json')['pins']==digest(F/'bound.json'),'training receipt')
    for file in (F/'data_verified.json',R/'config_C.json',R/'base_code/editable_models.py',R/'base_code/train_pair.py',
                 R/'engine/scene/waymo_loader2.py',R/'code/capture_box_init.py',R/'code/models.py'):
        check(digest(file)==bound['files'][str(file)],f'code/config mismatch {file}')
    for key,row in initial['inputs'].items():
        check(digest(R/key)==row['sha256'],f'copied data drift {key}')
    for key in ('capture_box_mask','capture_box_receipt'):
        check(digest(cfg[key])==initial['external'][cfg[key]],f'capture drift {key}')
    check(digest(cfg['capture_box_mask'])==selection['native_mask_sha256']==capture['mask_sha256'],'capture SHA')
    check(digest(R/'cache/road_map.npz')==selection['road_map_sha256'],'road SHA')
    check(digest(MV/'frames.json')==laser['inputs'][str(MV/'frames.json')],'trajectory SHA')
    check(sha((DATA/'s1_dz.json').read_bytes())==sources['offsets'],'Z offsets')
    check(len(act)==len(set(act))==16 and sorted(act)==act and len({roster[a] for a in act})==16,'owner order')
    mapping=W/'hugsim_alignment_20261206/data/actor_mapping.json'
    check({str(a):roster[a] for a in act}==read(mapping)['owner_to_track'],'owner to track cross-check')
    check(p['train_count']==199 and p['train_views']==597 and p['validation_views']==0,'wrong run')
    files=sorted(DATA.glob('points3d_dynamic_*.ply'))
    check([str(q) for q in files]==cfg['followup_scene_spec']['actor_ply_paths'],'ordered source files')
    check([int(q.stem.split('_')[-1]) for q in files]==act,'actor row order')
    check(capture['status']=='SOURCE_CAPTURE_BOXES_APPLIED' and capture['optimizer_updates']==0,'capture not applied at step 0')
    check(laser['source']==digest(HERE/'laser.py') and laser['actors']==act,'independent reference')
    check(digest(W/'joint_layers_shadow_20261129/ops/prepare_cpu.py')==read(SCENE/'geometry.json')['fusion'],'road fusion source')
    return p,selection,capture,road,sources,laser,verified['seed']


def read_seeds():
    protocol,selection,capture,road,sources,laser,proof=check_data()
    xyz,raw=ply(DATA/'points3d.ply')
    check(sorted(set(raw))==TRAIN,'static source frame set')
    check(digest(DATA/'points3d.ply')==selection['reference_static_sha256']==sources['ply']['points3d.ply']['new'],'static sha')
    dxyz=[];draw=[];owner=[];meta={}
    counts=protocol['actor_seed_counts']
    for a in act:
        p=DATA/f'points3d_dynamic_{a:03}.ply'
        x,r=ply(p)
        check(digest(p)==sources['ply'][p.name]['new'] and len(x)==counts[str(a)]==sources['ply'][p.name]['n'],p)
        start=sum(map(len,dxyz))
        meta[name(a)]=dict(owner=a,track=roster[a],count=len(x),source_raws=len(set(r)),first=int(r.min()),
             last=int(r.max()),initial_rows_half_open=[start,start+len(x)],ply_sha256=digest(p))
        dxyz.append(x);draw.append(r);owner.append(np.full(len(x),a,dtype='i2'))
    dyn=np.concatenate(dxyz);dr=np.concatenate(draw);tags=np.concatenate(owner)
    check(len(dyn)==protocol['dynamic_initial_points']==proof['dynamic'],'dynamic total')
    blob=(SCENE/'seed_rows.npz').read_bytes()
    check(sha(blob)==selection['seed_rows_sha256'],'lineage receipt')
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        check(np.array_equal(z['raw'],raw),'static time mismatch')
        native,kept,uid,ids=[z[k] for k in ('native','kept','uid','road_ids')]
    check(np.array_equal(uid[native],np.arange(n(native))) and (uid[~native]==-1).all(),'static row order')
    check(np.array_equal(ids,road['road_ids']),'supplement order')
    with np.load(R/'cache/road_map.npz',allow_pickle=False) as z:
        roads=z['xyz'][ids]
        rr=z['source_raw'][ids]
        check(np.isin(rr,TRAIN).all() and (z['views'][ids]>=2).all() and (z['rmse_m'][ids]<.12).all(),'supplement support')
    T=np.loadtxt(DATA/'transform_matrix.txt')
    with np.load(cfg['capture_box_mask'],allow_pickle=False) as z:
        model=z['xyz_model'];reject=z['remove']
    world=np.concatenate([(np.pad(xyz[native],((0,0),(0,1)),constant_values=1)@T.T)[:,:3],roads])
    check(np.array_equal(world.astype('<f4'),model),'reconstructed step-0 coordinates')
    check(not reject[n(native):].any() and np.array_equal(kept[native],~reject[:n(native)]) and not kept[~native].any(),'capture lineage')
    check(sha(np.flatnonzero(~reject).astype('<i8').tobytes())==selection['kept_lineage_i64_sha256']==capture['kept_lineage_sha256'],'UID receipt')
    check(sha(model[~reject].tobytes())==capture['retained_parameter_sha256']['xyz'],'actual GPU step-zero retained XYZ')
    near=cKDTree(dyn).query(xyz,k=1,distance_upper_bound=.1,workers=1)[0]<.1
    check(not np.any(native&near),'static/dynamic pruning')
    check(n(~near&~native)==road['original_static_excluded']==protocol['static_initial_body_exclusions'],'body filter count')
    check(n(native)==road['original_static_kept']==selection['ordinary_before'],'ordinary static count')
    check(n(kept)==selection['ordinary_after'] and len(rr)==capture['roads_retained'],'retention')
    check(len(model)==capture['rows_before']==protocol['static_initial_points']==proof['static_before'],'loaded static count')
    check(n(kept)+len(rr)==capture['rows_after']==proof['static_after'] and n(reject)==capture['removed'],'retained count')
    rxyz=(np.pad(roads.astype(float),((0,0),(0,1)),constant_values=1)@np.linalg.inv(T).T)[:,:3]
    stats=dict(source=len(xyz),source_times=len(set(raw)),removed_near_dynamic=n(near),
        removed_body=n(~near&~native),ordinary_before=n(native),ordinary_after=n(kept),
        removed_capture=n(reject),roads=len(roads),road_source_raws=len(set(rr)),
        total_before=len(model),total_after=n(~reject),xyz_sha256=capture['retained_parameter_sha256']['xyz'],
        lineage_sha256=capture['kept_lineage_sha256'])
    stage=np.where(kept,3,np.where(native,2,np.where(near,0,1)))
    return (np.concatenate((dyn,xyz,rxyz)),np.concatenate((dr,raw,rr)),
            np.concatenate((tags,np.zeros(len(xyz),dtype='i2'),np.full(len(rr),-1,dtype='i2'))),
            np.r_[np.full(len(dyn),-1),stage,np.full(len(rr),4)],stats,meta,sources,laser)

def scan():
    xyz,time,owner,step,static,actors,sources,laser=read_seeds()
    frames=read(MV/'frames.json')
    zshift=np.array(read(DATA/'s1_dz.json')['dz_m'])
    check(len(frames)==len(zshift)==199,'trajectory dimensions')
    ob=[]
    for i,frame in enumerate(frames):
        key=f'observations/{i:03}.json'
        p=Path(cfg['editable_observations'])/key
        check(digest(p)==sources['observations'][key],p)
        src=read(p)
        check(src['raw']==i==frame['raw'] and src['timestamp_micros']==frame['timestamp_us'],'observation time')
        ob.append({b['track']:b for b in src['boxes']})
    median={a:np.median([sample[roster[a]]['dimensions'] for sample in ob if roster[a] in sample],axis=0)/2
            for a in act}
    inv={v:k for k,v in roster.items()}
    def totalmap():return defaultdict(Counter)
    evidence=totalmap();stages=totalmap();foreign=Counter();conflict=Counter();overlap=Counter();disagreement=Counter()
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    samples=[];max_error=0.;max_center=0.;road_heights=[]
    side_summary=totalmap()
    correspondences=Counter()
    views={(v['raw'],v['camera']):v for v in read(cfg['front3_views'])}
    check(digest(cfg['front3_views'])==cfg['front3_views_sha256'],'physical views')
    time_records=Counter();sensor=hashlib.sha256();clamp=defaultdict(list)
    keys=('near_dynamic','body','capture','ordinary_kept','road_fused')
    for i,frame in enumerate(frames):
        file=f'0065{i:03}'
        cloud=(DATA/f'velodyne/{file}.bin').read_bytes()
        sensor.update(cloud)
        if i not in TRAIN:continue
        ref=DATA/f'pose/{file}.txt'
        check(digest(ref)==sources['poses'][file+'.txt'],ref)
        pose=np.loadtxt(ref)
        ego=np.array(frame['T_world_from_ego']);ego[2,3]+=zshift[i]
        check(np.max(abs(ego-pose))<1e-7,ref)
        sensor_points=np.frombuffer(cloud,dtype='<f4').reshape(-1,6)[:,:3]
        select=time==i
        points=xyz[select];tags=owner[select];stage=step[select]
        real=tags>=0
        local=(points-pose[:3,3])@pose[:3,:3]
        # The PLY stores world positions in float32 at a ~2300 m map coordinate.
        # Match within 0.5 mm. Require only one recorded return in that radius.
        dist,idx=cKDTree(sensor_points).query(local[real],k=2,distance_upper_bound=.0005,workers=1)
        matched=np.r_[np.isfinite(dist[:,0]),np.zeros(n(~real),bool)]
        unique=np.r_[np.isfinite(dist[:,0])&~np.isfinite(dist[:,1]),np.zeros(n(~real),bool)]
        check(np.array_equal(np.flatnonzero(real),np.arange(n(real))),'seed ordering')
        max_error=max(max_error,float(dist[:,0][np.isfinite(dist[:,0])].max()))
        indices=np.zeros(len(tags),dtype=int)
        indices[matched]=idx[np.isfinite(dist[:,0]),0]
        time_records.update(matched=n(matched),ambiguous=n(matched&~unique),unmatched=n(real&~matched))
        # Look for any unique source return assigned to multiple owners.
        q=np.zeros(len(sensor_points),dtype='i2')-1
        r=np.full(len(sensor_points),32767,dtype='i2')
        used=unique&((tags>0)|(stage==3))
        np.maximum.at(q,indices[used],tags[used]);np.minimum.at(r,indices[used],tags[used])
        for j in np.flatnonzero(q>r):
            overlap[f"{int(r[j])}->{int(q[j])}"]+=1
        # Independently use acquisition-time boxes for every vehicle, including non-roster actors.
        # Road source_raw is only a representative of a fused cluster, never an exact return ID.
        test=local.copy()
        test[unique]=sensor_points[indices[unique]]
        tree=cKDTree(test)
        any_box=np.zeros(len(tags),bool)
        padded=np.zeros(len(tags),np.uint8)
        interior=np.zeros(len(tags),np.int16)
        objects={obj["track_id"]:obj for obj in frame["objects"]}
        for track,obj in objects.items():
            half=np.array(obj["dimensions"])/2
            center=np.array(obj["center_vehicle"])
            angle=obj["heading_vehicle"]
            c,s=math.cos(angle),math.sin(angle)
            rot=np.array(((c,-s,0),(s,c,0),(0,0,1)))
            row=np.array(tree.query_ball_point(center,np.linalg.norm(half+.05)+1e-6),dtype=int)
            if not len(row):continue
            offset=(test[row]-center)@rot
            in_box=(abs(offset)<=half).all(1)
            padded[row[(abs(offset)<=half+.05).all(1)]]+=1
            if obj['type']!=1:continue
            any_box[row[in_box]]=True
            road_heights.extend((offset[in_box&(tags[row]==-1),2]+half[2]).tolist())
            body=in_box&(offset[:,2]>-half[2]+.20)
            interior[row[body]]=inv.get(track,254)
        interior[padded!=1]=0
        # Independent target-scan visible beam maps use seed-free ID and occlusion checks.
        # Deduplicate beam support shared across the three physical views.
        seen=np.zeros(len(tags),dtype='i2')
        for k in range(3):
            p=FOCUS/f'{i:03}_{k}.npz'
            check(digest(p)==laser['files'][p.name],p)
            with np.load(p,allow_pickle=False) as z:
                orig=z['ev_id'];ids=z['ev_track'];xx=z['ev_x'];yy=z['ev_y']
            table=np.zeros(len(sensor_points),dtype='i2')
            table[orig]=ids
            cur=np.where(unique,table[indices],0)
            check(not ((cur>0)&(seen>0)&(cur!=seen)).any(),'camera registration conflict')
            seen=np.maximum(cur,seen)
            if k>0:
                view=views[i,CAM[k]]
                def get(f):
                    b=Path(view[f]).read_bytes()
                    check(sha(b)==view["input_sha256"][f],"side source "+f)
                    return np.load(io.BytesIO(b),allow_pickle=False) if f=="semantic" else cv2.imdecode(np.frombuffer(b,dtype="B"),-1)
                im=get("instance");seg=get("semantic");valid=get("valid")>0
                ok=valid&np.isin(im,act)&(seg>=13)&(seg<=18)
                positive=np.where(ok,im,0).astype("B")
                lo=cv2.erode(positive,np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=255)
                hi=cv2.dilate(positive,np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
                core=np.where((lo==hi)&(hi>0),lo,0)
                core[np.bincount(core.ravel(),minlength=256)[core]<8]=0
                hit=unique&(tags>0)&(cur==tags)
                table[orig]=positive[yy,xx]
                assignment=table[indices[hit]]
                table[orig]=core[yy,xx]
                mark=table[indices[hit]]
                expected=tags[hit]
                side_summary[CAM[k]].update(visible_seed_rows=n(hit),correct=n(assignment==expected),
                  no_positive=n(assignment==0),different_id=n((assignment>0)&(assignment!=expected)),
                  different_id_core=n((mark>0)&(mark!=expected)))
                for a,b in zip(expected[(mark>0)&(mark!=expected)],mark[(mark>0)&(mark!=expected)]):
                    correspondences[f'{CAM[k]} {name(int(a))}->{name(int(b))}']+=1
        for a in sorted(set(tags[tags>0].tolist())):
            key=name(a);label=roster[a]
            check(label in ob[i] and label in objects and objects[label]['type']==1,('absent owner',i,key))
            box=ob[i][label]
            mat=np.array(box['world_from_actor']).reshape(4,4)
            center=pose[:3,:3]@objects[label]['center_vehicle']+pose[:3,3]
            max_center=max(max_center,float(np.linalg.norm(mat[:3,3]-center)))
            rot=Rotation.from_matrix(mat[:3,:3]).as_matrix()
            take=tags==a
            rel=(points[take]-mat[:3,3])@rot
            edge=(np.abs(rel)-np.array(box['dimensions'])/2).max(1)
            limit=median[a]+cfg['editable_init_box_margin_m']
            movement=np.linalg.norm(rel-np.clip(rel,-limit,limit),axis=1)
            clamp[a].extend(movement[movement>1e-6].tolist())
            under=take&unique
            other=under&(interior>0)&(interior!=a)
            mismatch=under&(seen>0)&(seen!=a)
            evidence[key].update(source_matched=n(take&matched),source_unique=n(under),
                    inside_own=n(edge<=0),outside_own_gt_5cm=n(edge>.05),clamp_estimate=n(movement>1e-6),
                    exclusive_same=n(under&(interior==a)),exclusive_other=n(other),
                    visible_same=n(under&(seen==a)),visible_other=n(mismatch))
            for b in interior[other]:foreign[f'{key}->{name(int(b))}']+=1
            for b in seen[mismatch]:disagreement[f'{key}->{name(int(b))}']+=1
            if (other|mismatch).any() and len(samples)<20:
                j=np.flatnonzero(other|mismatch)[0]
                samples.append(dict(raw=i,owner=key,return_id=int(indices[j]),box=int(interior[j]),visible=int(seen[j])))
        for j,key in enumerate(keys):
            mask=stage==j
            stages[key].update(rows=n(mask),matched=n(mask&matched),unique=n(mask&unique),
                 inside_vehicle_box=n(mask&any_box),exclusive_elevated=n(mask&(interior>0)),
                 visible_vehicle=n(mask&(seen>0)))
            if j==3:
                for a in seen[mask&(seen>0)]:conflict[name(int(a))]+=1
    check(max_center<.001,('track/pose registration m',max_center))
    check(n(owner>=0)==time_records['matched']+time_records['unmatched'],'source join')
    check(sensor.hexdigest()==laser['scans'],'sensor file series digest')
    for a in act:
        row=actors[name(a)]
        row.update(evidence[name(a)])
        row['clamp_nonzero_m_min_p50_p95_max']=quant(clamp[a])
    static['by_stage']=stages
    static['road_box_base_distance_m_min_p50_p95_max']=quant(road_heights)
    static['road_above_contact_band']=sum(x>cfg['editable_contact_band_m'] for x in road_heights)
    static['retained_foreground_owners']=conflict
    return dict(side_seed_supervision=dict(summary=side_summary,core_conflicts=correspondences),static=static,dynamic=dict(total=n(owner>0),actors=actors,
        seed_to_foreign_box=foreign,seed_to_visible_other=disagreement,independent_examples=samples),
        source=dict(scans_sha256=sensor.hexdigest(),source_poses_and_ply_sha256=digest(SCENE/'sources.json'),
        source_times=len(TRAIN),raw_view_times=199,stored_points=n(owner>=0),matching=time_records,
        max_nearest_error_m=max_error,matched_multiowner=overlap,max_track_center_error_m=max_center,
        laser_index=digest(FOCUS/'index.json'),seed_rows_sha256=read(cfg['capture_box_receipt'])['seed_rows_sha256'],
        capture_receipt=digest(JOB/'capture_box_initialization.json'),run_receipt=digest(JOB/'loaded_protocol.json')))

def findings(r):
    d,s,t=r['dynamic'],r['static'],r['source']
    f=[issue('SEED_BINDING','info',f"Checked {len(act)} owners against file order, training counts and independent track mapping."),
       issue('SOURCE_MATCH','info',f"{t['matching']['matched']} PLY rows matched the same timestamp within 0.5 mm."),
       issue('STATIC_LINEAGE','info',f"{s['total_after']} retained static XYZ rows and source UIDs agree with the step-zero capture receipt.")]
    def add(test,code,level,detail):
        if test:f.append(issue(code,level,detail))
    add(t['matching']['unmatched'],'NO_SOURCE_MATCH','block','At least one PLY seed lacks a source-return match within 0.5 mm.')
    add(t['matching']['ambiguous'],'AMBIGUOUS_RETURN','review',f"{t['matching']['ambiguous']} rows match multiple returns. These rows are excluded from return-level identity claims.")
    add(t['matched_multiowner'],'MULTIPLE_SEED_OWNERS','block','One source return has more than one retained owner.')
    add(d['seed_to_foreign_box'] or d['seed_to_visible_other'],'DYNAMIC_ID_CONFLICT','block','A dynamic seed matches an exclusive elevated return from another track.')
    add(s['retained_foreground_owners'] or s['by_stage']['ordinary_kept']['exclusive_elevated'],'STATIC_FOREGROUND','block','Retained ordinary static seeds include elevated vehicle returns.')
    add(s['by_stage']['ordinary_kept']['inside_vehicle_box'],'STATIC_BOX_OVERLAP','review','Check retained ordinary static points inside source-time vehicle boxes.')
    add(s['road_above_contact_band'],'FUSED_ROAD_HEIGHT','review','A fused road seed intersects a vehicle above the contact band at its color witness time.')
    add(s['by_stage']['road_fused']['inside_vehicle_box'],'ROAD_BOX_OVERLAP','info',
        f"{s['by_stage']['road_fused']['inside_vehicle_box']} fused road centers intersect vehicle boxes at the representative frame. Above contact band {s['road_above_contact_band']}.")
    for label,v in d['actors'].items():
        add(v['source_raws']==1,'SINGLE_RAW_SEEDS','review',f"{label} has {v['count']} seeds from raw {v['first']} only.")
        add(v['clamp_estimate'],'CANONICAL_CLAMP','review',f"{label} has {v['clamp_estimate']} projected canonical positions outside the initialization margin.")
    outside=sum(v['count']-v['inside_own'] for v in d['actors'].values())
    large=sum(v['outside_own_gt_5cm'] for v in d['actors'].values())
    add(outside,'DYNAMIC_BOUNDARY','review',f"{outside} rows outside the unexpanded box. Beyond 5 cm {large}.")
    if r['side_seed_supervision']['core_conflicts']:
        f.append(issue('SIDE_OWNER_MISMATCH','review','Some tied source returns receive a different positive training owner in a side-camera identity core. Check 2D supervision separately.'))
    return f


def audit():
    try:
        if not __debug__:raise ValueError("assertions required")
        for path in (HERE,W):
            check(shutil.disk_usage(path).free>10**10,'disk pressure')
        r=scan()
        r['findings']=findings(r)
    except Exception as exc:
        r=dict(findings=[issue('INITIALIZATION_INCOMPLETE','block',type(exc).__name__+' '+str(exc)[:500])])
    r.update(status='BLOCK' if any(x['severity']=='block' for x in r['findings']) else 'PASS_WITH_REVIEW'
             if any(x['severity']=='review' for x in r['findings']) else 'PASS',
        scene='065',script_sha256=digest(__file__),run=str(JOB),runtime=str(R),training_updates=0,
        method=[
            'Full B6 formal initialization. Stored raw clock is round((nx+1.98)/0.02). File order fixes owner. Matching uses the unmodified acquisition scan transformed by the corrected ego pose.',
            'Track geometry comes from the capture frame. Unique elevated returns are inside one vehicle, above its bottom by 0.20 m and not within 0.05 m of another object box. Camera checks use the independent visible return indices.',
            'Ordinary static seeds use the recorded row-level lineage and the recomputed 0.1 m exclusion. Kept coordinates and UID sequence are checked against the step-zero GPU receipt.',
            'Road centers are spatial medians in 0.20 m cells. source_raw is a color witness. Only representative box intersections are testable from the saved road table.',
            'Canonical clamping is estimated in meters from source poses and median dimensions. The audit does not read the learned Gaussians or estimate visibility of unannotated foreground.',
            'Side supervision counts matched PLY rows at projected beam locations. They indicate contradictory labels, not measured gradients. Legacy front and high-resolution RGB resampling are outside that count.'])
    return r


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true');ap.add_argument('--gate',action='store_true')
    args=ap.parse_args()
    out=audit()
    payload=json.dumps(out,allow_nan=False,separators=(',',':'),sort_keys=True).encode()+b'\n'
    if args.write and not any(e['code']=='INITIALIZATION_INCOMPLETE' for e in out['findings']):
        if not FILE.exists():
            with FILE.open('xb') as stream:stream.write(payload)
        check(FILE.read_bytes()==payload,'existing initialization report differs')
    print(payload.decode(),end='')
    if args.gate and out['status']=='BLOCK':raise SystemExit(2)
