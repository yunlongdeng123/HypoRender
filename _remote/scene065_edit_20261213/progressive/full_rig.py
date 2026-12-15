"""R04 progressive rightward 1 m pulse. Native S1 35K only, no diffusion.

Run on AutoDL in progressive using drivingeditor Python -Bu, CUDA masked,
taskset on two cores, BLAS/OpenMP limited to one. All artefacts are isolated
in full_right10_01. The pre-existing native time series is read only.
"""
from pathlib import Path
import argparse
import gc
import importlib.util
import json
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE/"full_right10_01"
sys.path.insert(0,str(HERE/"lane_render01"))
import lane_render as lr
import lateral_cases as lat
from tri_observation import CAM,MODEL,NATIVE,Scene,read,png,digest,sha,proof,require

CASE="right10"
GOLD=HERE/"gpu_runs/right05_full01"
KEYS={"four":[39,58,77,145],"clip":list(range(48,65)),"complete":list(range(199))}
MOVING=set(range(21,96))


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(".part")
        tmp.write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")
        tmp.replace(path)
    require(read(path)==data,"Existing different receipt "+str(path))
    return sha(path)


def link(source,dest,pin):
    require(source.resolve(strict=True)==source and sha(source)==pin,"Source bytes")
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        os.link(source,dest)
    require(dest.resolve(strict=True)==dest and sha(dest)==pin,"Invalid reuse")
    return pin


def physical(route,scene):
    """Rebuild all boxes, including non-renderable vehicles and people."""
    states=[scene.state(i) for i in range(199)]
    names=sorted({k for s in states for k in s["actors"]})
    boxes=np.full((199,len(names),5),np.nan)
    actor_sha=[]
    for i,s in enumerate(states):
        actor_sha.append(proof(s["actors"]))
        for name,b in s["actors"].items():
            boxes[i,names.index(name)]=[*b["xyz_map_m"][:2],b["yaw_rad"],*b["dimensions_m"][:2]]
    a9=[s["actors"]["a9"] for s in states]
    ego=route.ego
    xy=ego[:,:3,3]+ego[:,:3,:3]@[1.458,0,.9]
    frame=np.c_[xy[:,:2],np.arctan2(ego[:,1,0],ego[:,0,0]),np.tile([5.224,2.05],(199,1))]
    data=dict(names=names,boxes=boxes,ego=frame,poses=np.array(route.original),K=np.array(route.K),
              stamps=scene.timestamps,a9_z=[b["xyz_map_m"][2] for b in a9],
              a9_h=[b["dimensions_m"][2] for b in a9])
    require(np.all(np.isfinite(boxes[:,names.index("a9")])) and
            sum(b["type"]==1 for b in states[58]["actors"].values())>0,"Roster mismatch")
    return data,actor_sha


def trajectory(route,scene):
    data,actors=physical(route,scene)
    t=(np.asarray(scene.timestamps)-scene.timestamps[0])*1e-6
    # The original pulse solver only admits <=0.5 m. Explicitly derive the
    # independent one-metre quintic and verify against the logged half pulse.
    dist,speed,acc=np.add(lat.curve(t,20,58,1.),lat.curve(t,58,96,-1.))
    yaw=data["ego"][:,2]
    right=np.c_[np.sin(yaw),-np.cos(yaw),np.zeros(len(yaw))]
    xyz=right*dist[:,None]
    registered=2*np.array([r["ego_delta_map_m"] for r in scene.plan])
    metres=2*np.array([r["ego_right_m"] for r in scene.plan])
    require(np.max(abs(xyz-registered))<1e-14 and np.max(abs(dist-metres))<1e-14
            and set(np.flatnonzero(dist))==MOVING and dist[58]==1 and not speed[[20,58,96]].any()
            and not acc[[20,58,96]].any() and np.max(abs((right[:,:2]*lat.geo.unit(yaw)).sum(1)))<1e-12,
            "Invalid single-axis sweep")
    # Use the exact recorded half-pulse values after independent verification
    # so cross-platform libm differences never affect the downstream query.
    xyz,dist=registered,metres
    summary,pixel,front,rear,gaps=lat.audit(data,xyz,False)
    summary.update(peak_speed_mps=float(abs(speed).max()),peak_accel_mps2=float(abs(acc).max()))
    rows=[]
    for i in range(199):
        before=route.original[i]
        delta=lr.translation(xyz[i])
        after=delta@before
        err=float(np.max(abs(np.linalg.inv(before[1])@before-np.linalg.inv(after[1])@after)))
        require(err<1e-8 and np.array_equal(after[:,:3,:3],before[:,:3,:3]),"Edited rig changed")
        route.states[CASE,i]=(after,delta,err)
        rows.append(dict(raw=i,timestamp_us=scene.timestamps[i],time_s=float(t[i]),
                         ego_delta_map_m=xyz[i].tolist(),ego_right_m=float(dist[i]),
                         ego_right_speed_mps=float(speed[i]),ego_right_accel_mps2=float(acc[i]),
                         a9_delta_map_m=[0.,0.,0.],a3_active=True,actors_sha256=actors[i],
                         active_actors=int(np.isfinite(gaps[i]).sum()),min_margin_m=float(np.nanmin(gaps[i])),
                         nearest=data["names"][np.nanargmin(gaps[i])],gap_m=float(front[i]),
                         rear_gap_m=float(rear[i]) if np.isfinite(rear[i]) else None,
                         rig_error=err,a9_front_xyxy_px=lat.geo.rounded(pixel[i])))
    return dict(case=CASE,checkpoint=MODEL,frames=199,fps=10,scene=scene.scene,
                operation="R04 extension",kind="horizontal right pulse with original attitude",
                controls=dict(start_raw=20,peak_raw=58,return_raw=96,peak_right_m=1.),
                summary=summary,rows=rows)


def image(dest,rgb):
    if not dest.exists():
        with dest.open("xb") as f:
            Image.fromarray(rgb).save(f,"PNG",compress_level=2)
    key=sha(dest)
    require(np.array_equal(png(dest,key,rgb.ndim==2,NATIVE),rgb),"Output image drift "+str(dest))
    return key


def array(dest,a):
    require(a.dtype==np.float32 and np.isfinite(a).all(),"Weight dtype or finite error")
    if not dest.exists():
        with dest.open("xb") as f:
            np.save(f,a,allow_pickle=False)
    require(np.array_equal(np.load(dest,allow_pickle=False),a),"Weight drift")
    return sha(dest)


def owner_table(view):
    out={}
    for tag in lr.na.gpu.NAMES.values():
        y,x=np.where((view["owner"]==tag)&(view["alpha"]>.15))
        out[str(tag)]=dict(n=int(len(x)),box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None)
    return out


def layer_tap(worker):
    spec=importlib.util.spec_from_file_location("full_rig_layer_tap",HERE/"lateral_qwen_static.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.JOB=ROOT/"observer"
    mod.JOB.mkdir(exist_ok=True)
    return mod.instrument(worker.backend)


def render(worker,tap,scene,step,cam,prior,entry):
    i=step["raw"]
    orig=GOLD/"native/right05"/cam/entry.name
    calibration=scene.calibration(i,cam,prior)
    require(prior==read(orig/"receipt.json") and prior["gold_error"]==0 and
            prior["edit"]["delete"] is None and not any(prior["edit"]["a9_delta"]),"Bad logged source")
    entry.mkdir(parents=True,exist_ok=True)
    files={n:link(orig/n,entry/n,prior["files"][n]) for n in ("base.png","base_owner.png")}
    base=png(entry/"base.png",files["base.png"],size=NATIVE)
    baseline=png(entry/"base_owner.png",files["base_owner.png"],True,NATIVE)
    require(digest(base.tobytes())==prior["base"],"Recorded RGB mismatch")
    T=calibration["T_map_camera"].copy()
    T[:3,3]+=np.array(step["ego_delta_map_m"])*.5
    check=worker.route.states[CASE,i][0][worker.k]
    require(np.max(abs(check-T))<1e-8,"Formula and registered camera disagree")
    original=worker.query(i)
    e=abs(original["rgb"].astype(float)-base)
    require(e.mean()<.12 and np.percentile(e,99.9)<=6 and np.mean(original["owner"]!=baseline)<.005,
            "35K CPU replay error")
    moving=i in MOVING
    if moving:
        view=worker.query(i,CASE)
        require(view["actors"]==original["actors"] and view["shadow"]==original["shadow"]
                and np.max(abs(view["T_map_camera"]-T))<1e-8,"Non-camera state drift")
        rgb,owner=view["rgb"],view["owner"]
        visible=tap[:,:,0].copy()
        linear=tap[:,:,1:].copy()
        solo=worker.backend.render(worker.expected@np.linalg.inv(worker.backend.T),{},worker.backend.tags)
        a=solo["alpha"]
        close=float(np.max(abs(tap[:,:,0]-a)))
        require(close<2e-4 and not solo["owner"].any() and (visible-a).max()<2e-4 and
                not ((a==0)&(visible>0)).any() and visible.min()>=0
                and abs(np.rint(linear.clip(0,1)*255)-rgb).max()<=1,"Native visibility")
        weight=np.divide(visible,a,out=np.zeros_like(a),where=a>0)
        files.update({n+".png":image(entry/(n+".png"),im)
                      for n,im in (("native",rgb),("owner",owner),("static",solo["rgb"]))})
        files["static_weight.npy"]=array(entry/"static_weight.npy",weight)
        files["rgb_linear.npy"]=array(entry/"rgb_linear.npy",linear)
        target=owner_table(view)
        basis="timed_cpu_35k"
    else:
        view=original
        rgb,owner=base,baseline
        require(prior["rgb"]==prior["base"] and prior["changed"]==0,"Reused moving source")
        files["native.png"]=link(orig/"base.png",entry/"native.png",files["base.png"])
        files["owner.png"]=link(orig/"base_owner.png",entry/"owner.png",files["base_owner.png"])
        target=prior["source"]
        close=None
        basis="verified_logged_gpu_35k"
    changed=int(np.any(base!=rgb,axis=2).sum())
    require((changed>0)==moving and view["exposure"]==prior["exposure"]
            and np.max(abs(view["K"]-prior["K"]))<1e-8,"Native clock or identity")
    row=dict(raw=i,edit=dict(ego_delta=step["ego_delta_map_m"],a9_delta=[0.,0.,0.],delete=None),
             exposure=prior["exposure"],gold_error=prior["gold_error"],rgb=digest(rgb.tobytes()),
             base=prior["base"],camera=check.tolist(),K=prior["K"],source=prior["source"],target=target,
             changed=changed,files=files,shadow_effect=0,closure=close,actor_pose_sha256=view["actors"],
             world_actors_sha256=step["actors_sha256"],cpu_replay_mae=float(e.mean()),
             cpu_replay_p999=float(np.percentile(e,99.9)),cpu_owner_delta=int(np.sum(original["owner"]!=baseline)),
             timestamp_us=step["timestamp_us"],camera_timestamp_s=calibration["exposure_timestamp_s"],
             render_basis=basis,pose_error=view["pose_error"],static=bool(moving))
    save(entry/"receipt.json",row)
    return row


def check_frame(path,step,route,k):
    r=read(path/"receipt.json")
    i=step["raw"]
    require(r["raw"]==i and r["timestamp_us"]==step["timestamp_us"] and
            r["world_actors_sha256"]==step["actors_sha256"] and r["edit"]["ego_delta"]==step["ego_delta_map_m"]
            and r["static"]==(i in MOVING)==(r["changed"]>0) and r["gold_error"]==0
            and np.array_equal(route.states[CASE,i][0][k],r["camera"])
            and r["exposure"]==route.exposures[i][k] and r["cpu_replay_mae"]<.12
            and all(sha(path/n)==s for n,s in r["files"].items()),"Invalid native frame "+str(path))
    if i not in MOVING:
        require(r["base"]==r["rgb"] and r["files"]["base_owner.png"]==r["files"]["owner.png"],
                "Changed return frame")
    return r


def stage(which,route,scene,plan,pin):
    raws=KEYS[which]
    measured=time.monotonic()
    receipts={}
    diagnostics={}
    top=read(GOLD/"complete.json")
    require(top["checkpoint"]==MODEL and top["case"]=="right05" and top["verified"],"35K source")
    for k,cam in enumerate(CAM):
        folder=ROOT/"native"/CASE/cam
        prior=read(GOLD/"native/right05"/cam/"complete.json",top["receipts"][cam])["rows"]
        worker=None
        rows=[]
        try:
            for i in raws:
                dest=folder/f"raw{i:03d}"
                step=plan["rows"][i]
                if not (dest/"receipt.json").exists():
                    if worker is None:
                        worker=lr.TimedRig(route,k,ROOT)
                        tap=layer_tap(worker)
                    render(worker,tap,scene,step,cam,prior[i],dest)
                    if which=="four" or i%20==0:
                        print(which,cam,i,round(time.monotonic()-measured,1),flush=True)
                rows.append(check_frame(dest,step,route,k))
        finally:
            if worker is not None:
                worker.rt.b=worker.backend
                if hasattr(worker.rt,"temp"):
                    worker.rt.temp.close()
                del worker,tap
                gc.collect()
        meta=dict(verified=True,case=CASE,camera=cam,checkpoint=MODEL,training=0,probe=which!="complete",
                  pins=pin,frames=len(rows),fps=10,rows=rows)
        receipts[cam]=save(folder/(which+".json"),meta)
        diagnostics[cam]=dict(max_mae=max(r["cpu_replay_mae"] for r in rows),
            max_p999=max(r["cpu_replay_p999"] for r in rows),moving=sum(r["static"] for r in rows),
            identical=sum(r["changed"]==0 for r in rows),max_pose_error=max(r["pose_error"] for r in rows),
            max_weight_closure=max((r["closure"] or 0) for r in rows))
    summary=dict(case=CASE,checkpoint=MODEL,verified=True,stage=which,probe=which!="complete",
                 frames=len(raws),images=len(raws)*3,raws=raws,cameras=list(CAM),receipts=receipts,
                 binding=pin,training=0,recam=False,diagnostics=diagnostics,geometry=plan["summary"],
                 native_only=True,visual_verdict=None)
    checksum=save(ROOT/(which+".json"),summary)
    print(which,checksum,summary["images"],round(time.monotonic()-measured,1),flush=True)


def main(stop):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=2,"CPU only")
    ROOT.mkdir(exist_ok=True)
    route=lr.Route(HERE/"lane_render01/tri_lane_change.json")
    scene=Scene("right05")
    plan=trajectory(route,scene)
    plan_sha=save(ROOT/"plan.json",plan)
    refs={}
    for cam in CAM:
        f=scene.photos[70,cam]
        refs[cam]=link(Path(f["image"]),ROOT/"reference"/(cam+".png"),f["input_sha256"]["image"])
    pin=save(ROOT/"binding.json",dict(case=CASE,checkpoint=MODEL,plan_sha256=plan_sha,reference_raw=70,
        references=refs,source_sha256=sha(GOLD/"complete.json"),code={Path(f).name:sha(f) for f in
        (__file__,lr.__file__,lat.__file__,lat.geo.__file__,HERE/"lateral_qwen_static.py")},
        zero_policy="original GPU base PNG and owner after independent CPU replay",
        static_weight="35K visible weight divided by isolated static alpha, zero where absent"))
    print(plan["summary"],flush=True)
    for which in KEYS:
        stage(which,route,scene,plan,pin)
        if which==stop:
            break


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--through",choices=tuple(KEYS),default="complete")
    main(p.parse_args().through)
