"""Scene-065 pedestrian 31, same-sweep observations. CPU only.

Run with drivingeditor Python -B build.py four, then clip, then full.
The data root is three directories up from this script on AutoDL.
No neighbouring image, scan or motion estimate enters any output point.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
from pathlib import Path
import argparse
import hashlib
import io
import itertools
import json
import resource
import time

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
W=HERE.parent.parent
D=W/"OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065"
V=W/"S1_full_scene_retrain_20261206/prepared/views.json"
A=D/"instances/instances_info.json"
V_PIN="193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4"
A_PIN="e362703d1d320557e9283c60454149fe5cfd35f28a9989414f446447820393f5"
TRACK="hwjbzpqVKF5st6Cw21qCyg"
CAM=("front_left","front","front_right")
NATIVE=("front","front_left","front_right")
STAGES={"four":[38,51,58,77],"clip":list(range(48,65)),"full":list(range(199))}
SIGNS=np.array(list(itertools.product((-.5,.5),repeat=3)))
SCHEMA="ped31.same_sweep.v1"

def check(ok,reason):
    if not ok:
        raise ValueError(reason)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verified(p,pin):
    b=Path(p).read_bytes()
    check(digest(b)==pin,"Asset hash mismatch "+str(p))
    return b

def evidence(v,key):
    b=io.BytesIO(verified(v[key],v["input_sha256"][key]))
    if key=="semantic":
        out=np.load(b,allow_pickle=False)
    elif key=="depth":
        with np.load(b,allow_pickle=False) as z:
            out=z["depth"]
    else:
        with Image.open(b) as im:
            out=np.asarray(im)
    check(out.shape==((320,480,3) if key=="image" else (320,480)),key+" resolution")
    return out

def scene():
    views=json.loads(verified(V,V_PIN))
    actors=json.loads(verified(A,A_PIN))
    who,=[k for k,obj in actors.items() if obj["id"]==TRACK]
    check(actors[who]["class_name"]=="Pedestrian","Track class")
    table={(v["raw"],v["camera"][4:].lower()):v for v in views}
    check(len(table)==len(views)==597,"Three complete cameras")
    boxes=[{} for _ in range(199)]
    for key,obj in actors.items():
        labels=obj["frame_annotations"]
        for j,i in enumerate(labels["frame_idx"]):
            boxes[i][key]=(np.asarray(labels["obj_to_world"][j]),np.asarray(labels["box_size"][j]))
    intrinsics=[np.loadtxt(D/f"intrinsics/{NATIVE.index(c)}.txt").ravel() for c in CAM]
    pose={key:[] for key in ("raw","present","T_world_actor","T_source_actor","size","camera_delta")}
    for i in range(199):
        t,size=boxes[i].get(who,(np.eye(4),np.zeros(3)))
        delta=[]
        for j,c in enumerate(CAM):
            view=table[i,c]
            k=np.array(view["K"])
            orig=np.asarray(view["T_source_world_from_camera"])
            world=np.asarray(view["T_world_from_camera"])
            check(view["frame_timestamp_us"]==table[i,"front"]["frame_timestamp_us"],"Clock")
            check(np.allclose(orig[:3,:3],world[:3,:3],atol=1e-10,rtol=0),"Rotation")
            check(np.allclose(4*k[[0,1,0,1],[0,1,2,2]],intrinsics[j][:4],atol=.0001,rtol=0),"Intrinsics")
            delta.append(world[:3,3]-orig[:3,3])
        mapped=t.copy()
        if who in boxes[i]:
            mapped[:3,3]+=delta[1]
        for key,x in zip(pose,(i,who in boxes[i],mapped,t,size,delta)):
            pose[key].append(x)
    pose={k:np.asarray(v) for k,v in pose.items()}
    check(np.flatnonzero(pose["present"]).tolist()==list(range(15,199)),"Track roster changed")
    return who,table,boxes,pose

def blocked(origin,targets,boxes,who):
    """Segment intersection against other annotated dynamic objects before the point."""
    mask=np.zeros(len(targets),bool)
    for k,(t,size) in boxes.items():
        if k==who:
            continue
        a=(origin-t[:3,3])@t[:3,:3]
        b=(targets-origin)@t[:3,:3]
        parallel=np.abs(b)<1.e-10
        denom=np.where(parallel,1.,b)
        low,high=(-size/2-a)/denom,(size/2-a)/denom
        entry=np.where(parallel,-np.inf,np.minimum(low,high)).max(axis=1)
        exit_=np.where(parallel,np.inf,np.maximum(low,high)).min(axis=1)
        mask|=(entry<=exit_)&(entry<1)&(exit_>0)&~(parallel&(abs(a)>size/2)).any(axis=1)
    return mask

def observation(i,who,table,boxes):
    meta=dict(raw=i,split="val" if i%5==4 else "train",present=who in boxes,
              raw_returns=0,within_box=0,seeds=0,supervision=0,views={})
    best={}
    labels=[]
    if who not in boxes:
        for c in CAM:
            meta["views"][c]=dict(status="no_track")
        return meta,best,labels
    path=D/f"lidar/{i:03d}.bin"
    raw=path.read_bytes()
    meta["lidar_sha256"]=digest(raw)
    lidar=np.frombuffer(raw,np.float32).reshape(-1,14)
    xyz=lidar[:,3:6].astype(np.float64)
    del raw,lidar
    pose=D/f"ego_pose/{i:03d}.txt"
    meta["ego_sha256"]=digest(pose.read_bytes())
    E=np.loadtxt(pose)
    world=xyz@E[:3,:3].T+E[:3,3]
    del xyz
    t,size=boxes[who]
    idx=np.flatnonzero((np.abs(world-t[:3,3])<np.linalg.norm(size)/2+.1).all(axis=1))
    pt=(world[idx]-t[:3,3])@t[:3,:3]
    inside=(np.abs(pt)<=size*.5).all(1)
    meta["raw_returns"]=int((np.abs(pt)<=size*.5+.05).all(1).sum())
    ids=idx[inside]
    local=pt[inside]
    meta["within_box"]=len(ids)
    corners=SIGNS*size@t[:3,:3].T+t[:3,3]
    for cam,c in enumerate(CAM):
        v=table[i,c]
        K=np.array(v["K"])
        T=np.array(v["T_source_world_from_camera"])
        origin=T[:3,3]
        q=(corners-origin)@T[:3,:3] @ K.T
        m=meta["views"][c]=dict(status="outside_fov")
        if q[:,2].max()<.2:
            continue
        rect=q[:,:2]/np.maximum(q[:,2:],.1)
        if (rect.max(0)<0).any() or (rect.min(0)>=[480,320]).any():
            continue
        m["xyxy"]=(np.r_[rect.min(0),rect.max(0)]-.5).round(3).tolist()
        m["centre_blocked"]=bool(blocked(origin,t[None,:3,3],boxes,who)[0])
        if not len(ids):
            m["status"]="no_in_box_returns"
            continue
        rays=(world-origin)@T[:3,:3]@K.T
        z=rays[:,2]
        pixel=np.floor(rays[:,:2]/np.maximum(rays[:,2:],.1)).astype(int)
        in_frame=(z>1)&(pixel>=0).all(1)&(pixel<[480,320]).all(1)
        track_idx=np.flatnonzero(in_frame[ids])
        if not len(track_idx):
            m["status"]="no_in_frame_returns"
            continue
        sample=ids[track_idx]
        x,y=pixel[sample].T
        depth=z[sample]
        depth_all=np.full((320,480),np.inf)
        px,py=pixel[in_frame].T
        np.minimum.at(depth_all,(py,px),z[in_frame])
        first=depth<=depth_all[y,x]+.025
        foreground=blocked(origin,world[sample],boxes,who)
        static=evidence(v,"depth")[y,x]
        occluded=(static>.2)&(static<depth-.35)
        valid=evidence(v,"valid")[y,x]>0
        human=evidence(v,"semantic")[y,x]
        instance=evidence(v,"instance")[y,x]
        rgb=evidence(v,"image")[y,x]
        # Vehicle labels here are box projections. 255 means ignored, never a person ID.
        vehicle=(instance>0)&(instance!=255)
        person=human==11
        rider=human==12
        car=np.isin(human,[13,14,15,16,17,18])
        # Unknown and semantically conflicting returns remain low-confidence 3D evidence.
        conf=np.where(person,1.,np.where(rider,.72,np.where(car,.12,.28)))
        conf*=np.where(vehicle,.55,1.)
        ground=local[track_idx,2]<(-size[2]/2+.09)
        keep=first & ~foreground & ~occluded & valid & ~(ground & ~(person|rider))
        m.update(status="evaluated",in_frame=len(sample),farther=int((~first).sum()),
                 blocked_by_actor=int(foreground.sum()),blocked_by_static=int(occluded.sum()),
                 invalid=int((~valid).sum()),vehicle_box=int(vehicle.sum()),
                 floor_rejected=int((ground&~(person|rider)).sum()),human=int(person.sum()),
                 rider=int(rider.sum()),vehicle_semantic=int(car.sum()),accepted=0)
        seen=set()
        for k in np.argsort(depth,kind="stable"):
            if not keep[k] or (x[k],y[k]) in seen:
                continue
            seen.add((x[k],y[k]))
            key=int(sample[k])
            uv=rays[key,:2]/depth[k]-.5
            p=local[track_idx[k]]
            check(np.max(abs(p@t[:3,:3].T+t[:3,3]-world[key]))<1.e-6,"Actor roundtrip")
            values=dict(local=p,rgb=rgb[k],uv=uv,camera=cam,confidence=conf[k],depth=depth[k],
                        semantic=human[k],instance=instance[k],lidar_index=key)
            if key not in best or best[key]["confidence"]<conf[k]:
                best[key]=values
            labels.append(dict(sup_raw=i,sup_camera=cam,sup_x=x[k],sup_y=y[k],sup_weight=conf[k],
                               sup_depth=depth[k],sup_rgb=rgb[k],sup_semantic=human[k],
                               sup_instance=instance[k],sup_lidar_index=key))
        m["accepted"]=len(seen)
        m["accepted_person_or_rider"]=sum(q["sup_camera"]==cam and q["sup_semantic"] in (11,12)
                                          for q in labels)
    meta.update(seeds=len(best),supervision=len(labels),
                strong=sum(int(q["confidence"]>=.5) for q in best.values()))
    return meta,best,labels

def publish(path,write):
    tmp=path.with_suffix(path.suffix+".part")
    if tmp.exists():
        tmp.rename(tmp.with_suffix(f".{time.time_ns()}.bak"))
    with tmp.open("xb") as f:
        write(f)
    if path.exists():
        if path.read_bytes()==tmp.read_bytes():
            tmp.unlink()
            return
        path.rename(path.with_suffix(path.suffix+f".{time.time_ns()}.bak"))
    os.replace(tmp,path)

def dump(path,data):
    payload=(json.dumps(data,indent=1,allow_nan=False)+"\n").encode()
    publish(path,lambda f:f.write(payload))

def npz(path,values):
    publish(path,lambda f:np.savez(f,**values))
    with np.load(path,allow_pickle=False) as replay:
        check(set(replay.files)==set(values),"Keys")
        for k,v in values.items():
            check(np.array_equal(v,replay[k]),"Roundtrip "+k)
    return digest(path.read_bytes())

def collection(poses,items):
    arrays=dict(poses)
    pts=[]
    labels=[]
    off=[0]
    sup_off=[0]
    for meta,points,sup in items:
        pts.extend(points[k] for k in sorted(points))
        labels.extend(sup)
        off.append(len(pts))
        sup_off.append(len(labels))
    arrays.update(offsets=np.asarray(off,np.int64),sup_offsets=np.asarray(sup_off,np.int64))
    for keys,group in [("local rgb uv camera confidence depth semantic instance lidar_index",pts),
                       ("sup_raw sup_camera sup_x sup_y sup_weight sup_depth sup_rgb sup_semantic sup_instance sup_lidar_index",labels)]:
        for key in keys.split():
            name=key.removeprefix("sup_")
            dtype=(np.uint8 if name in ("camera","rgb","semantic","instance") else
                   np.int32 if name in ("raw","x","y","lidar_index") else np.float32)
            a=np.asarray([r[key] for r in group],dtype=dtype)
            if name in ("rgb","local","uv"):
                a=a.reshape(-1,2 if name=="uv" else 3)
            check(np.isfinite(a).all(),key)
            arrays[key]=a
    return arrays

def validate(values,table):
    q=values
    a,b=q["offsets"],q["sup_offsets"]
    check(a[-1]==len(q["local"]) and b[-1]==len(q["sup_weight"]),"Point coverage")
    check(np.all((q["confidence"]>0)&(q["confidence"]<=1)),"Confidence")
    err=0.
    for n,i in enumerate(q["raw"]):
        check((q["sup_raw"][b[n]:b[n+1]]==i).all(),"Supervision time")
        chunk=slice(a[n],a[n+1])
        check(len(np.unique(q["lidar_index"][chunk]))==a[n+1]-a[n],"Duplicate return")
        if not q["present"][n]:
            check(a[n]==a[n+1] and b[n]==b[n+1],"Absent label")
        t=q["T_source_actor"][n]
        world=q["local"][chunk]@t[:3,:3].T+t[:3,3]
        for cam in np.unique(q["camera"][chunk]):
            v=table[i,CAM[cam]]
            z=np.array(v["T_source_world_from_camera"])
            mask=q["camera"][chunk]==cam
            yy=(world[mask]-z[:3,3])@z[:3,:3]@np.array(v["K"]).T
            xy=yy[:,:2]/yy[:,2:]-.5
            err=max(err,float(np.max(abs(xy-q["uv"][chunk][mask]))))
    check(err<.001,"Projection")
    return err

def main(stage):
    start=time.monotonic()
    who,table,boxes,poses=scene()
    code=digest(Path(__file__).read_bytes())
    indices=STAGES[stage]
    checks={}
    for earlier in list(STAGES)[:list(STAGES).index(stage)]:
        old=json.loads((HERE/earlier/"metrics.json").read_bytes())
        check(old["verified"] and old["code"]==code and old["stage"]==earlier,"Invalid predecessor")
        checks.update({r["raw"]:r for r in old["frames"]})
    home=HERE if stage=="full" else HERE/stage
    home.mkdir(exist_ok=True)
    summary=dict(schema=SCHEMA,stage=stage,code=code,instances=A_PIN,views=V_PIN,
        pedestrian=31,track_id=TRACK,actor_key=int(who),camera_order=CAM,split="raw % 5 == 4 is val",
        interpretation="One sweep, actor-local metres, T_source_actor for S1 PhysicalViews. Pixel centres at integer coordinates. No future scans, crop fills, neighbouring colours or generated images.",
        masks="Original vehicle mask labels are projected boxes; 255 is ignored. No semantic mask becomes a physical presence decision.",
        weighting="At nearest valid depth, Cityscapes pedestrian 11: 1.0, rider 12: 0.72, vehicle semantics: 0.12, other: 0.28. Positive vehicle instance box factor 0.55. These are heuristic weights.",
        timing="Per-camera exposure pose and raw-time actor box. No actor interpolation or rolling shutter compensation.",
        training_updates=0,gpu=False,visual_acceptance=None,frames=[],packages={})
    if stage=="full":
        summary["poses_sha256"]=npz(home/"poses.npz",poses)
    replayed=0
    for split in ("train","val"):
        times=[i for i in indices if (i%5==4)==(split=="val")]
        if not times:
            continue
        subset={key:v[times] for key,v in poses.items()}
        items=[]
        for i in times:
            row=observation(i,who,table,boxes[i])
            if i in checks:
                check(row[0]==checks[i],"Different pilot result")
                replayed+=1
            items.append(row)
            summary["frames"].append(row[0])
        values=collection(subset,items)
        err=validate(values,table)
        file=home/(split+".npz")
        sig=npz(file,values)
        summary["packages"][split]=dict(file=file.name,sha256=sig,frames=len(times),
            present=int(subset["present"].sum()),seed_frames=int((np.diff(values["offsets"])>0).sum()),
            seeds=len(values["local"]),supervision=len(values["sup_raw"]),strong_seeds=int((values["confidence"]>=.5).sum()),
            projection_error_px=err,bytes=file.stat().st_size)
    summary["frames"].sort(key=lambda r:r["raw"])
    check([r["raw"] for r in summary["frames"]]==indices,"Coverage")
    summary.update(verified=True,predecessor_replays=replayed,elapsed_s=round(time.monotonic()-start,3),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(home/"metrics.json",summary)
    print(stage,summary["packages"],summary["peak_rss_kib"],summary["elapsed_s"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=STAGES)
    main(parser.parse_args().stage)
