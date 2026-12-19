"""Read one state per JSON line. No rollout history or offline appearance source.
All dynamic overrides including ego are absolute box centres in map x,y,yaw.
Unspecified actors advance to raw i through the native exposure-aware bank.
"""
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
JOB = HERE.parent
ROOT = JOB.parent / "scene065_edit_20261213/metric"
sys.path.insert(0, str(ROOT / "progressive"))
import native_adapter as na

gpu = na.gpu
check = gpu._require
# Keep all scratch files inside the isolated service, never in the upstream job.
gpu.tempfile = SimpleNamespace(TemporaryDirectory=lambda prefix,dir:
                              tempfile.TemporaryDirectory(prefix=prefix,dir=HERE))


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def matrix(ref, desired):
    target=np.asarray(desired)
    check(target.shape==(3,) and target.dtype.kind in "iuf" and np.isfinite(target).all()
          and not any(isinstance(v,bool) for v in desired), "Expected absolute map x,y,yaw")
    ref=np.array(ref,dtype=float)
    if np.max(np.abs(target-ref))<1e-9:
        return np.eye(4)
    angle=float(target[2]-ref[2])
    c,s=math.cos(angle),math.sin(angle)
    T=np.eye(4)
    T[:2,:2]=[[c,-s],[s,c]]
    T[:2,3]=target[:2]-T[:2,:2]@ref[:2]
    check(np.linalg.norm(T[:2,:2]@ref[:2]+T[:2,3]-target[:2])<1e-8,"Pose composition")
    return gpu._rigid(T)


def anchor(T, offset):
    if np.array_equal(T,np.eye(4)):
        return T
    shift=gpu.OFFSET-offset
    A=T.copy()
    A[:3,3]+=shift-T[:3,:3]@shift
    return gpu._rigid(A)


class Exposure(na.native._Exposure):
    def _camera(self,delta):
        cam=self.camera
        u=gpu.conjugate(self.rt.model_from_map,delta)
        if np.array_equal(u,np.eye(4)):
            return cam
        new=u@gpu._array(cam.c2w)
        inv=np.linalg.inv(new)
        edited=copy.copy(cam)
        edited.R,edited.T=inv[:3,:3].T.copy(),inv[:3,3].copy()
        edited.c2w=cam.c2w.new_tensor(new)
        edited.world_view_transform=edited.c2w.inverse().T.contiguous()
        edited.full_proj_transform=edited.world_view_transform@edited.projection_matrix
        edited.camera_center=edited.c2w[:3,3].contiguous()
        return edited


def init():
    binding=na.check()
    table=gpu._read(na.DATA/"actor_mapping.json")
    aliases=gpu._read(ROOT/"candidates.json")["aliases"]
    tags={a:table["track_to_owner"][tid] for a,tid in aliases.items() if tid in table["track_to_owner"]}
    check(tags["a17"]==18 and tags["a3"]==4 and tags["a9"]==10,"Wrong aliases")
    track=gzip.decompress((na.DATA/"physics/map_tracks.json.gz").read_bytes())
    rows=json.loads(track)["frames"]
    adapter=na.Adapter()
    rt=adapter.native.rt
    check(set(tags.values())==set(rt.b.bank.index),"Render membership")
    refs=[]
    for row in rows:
        off=np.array(row["map_offset"])
        ego=np.array(row["ego"])
        center=(ego@[1.458,0,.9,1])[:3]+off
        ref={"ego":[*center[:2],math.atan2(ego[1,0],ego[0,0])]}
        lookup={box["track_id"]:box for box in row["boxes"]}
        for a in tags:
            if aliases[a] in lookup:
                b=lookup[aliases[a]]
                ref[a]=[*(np.array(b["xyz"])+off)[:2],b["yaw"]]
        refs.append(ref)
    return SimpleNamespace(rig=adapter.rig,rt=rt,frames=rows,tags=tags,refs=refs,binding=binding)


def render(ctx,req):
    tic=time.perf_counter()
    i=req["raw"]
    check(type(i) is int and 0<=i<199,"Invalid raw")
    row=ctx.frames[i]
    if "timestamp_us" in req:
        check(row["timestamp_us"]==req["timestamp_us"],"Frame time mismatch")
    dst=Path(req["out"])
    check(dst.is_absolute() and dst==dst.resolve() and JOB in dst.parents, "Bad destination")
    dst.mkdir(parents=True,exist_ok=True)
    check(type(req["actors"]) is dict,"Bad actor list")
    offset=np.asarray(row["map_offset"])
    ref=ctx.refs[i]
    delta={}
    for a,state in sorted(req["actors"].items()):
        check(a in ref,"Actor unavailable: "+a)
        d=matrix(ref[a],state)
        if not np.array_equal(d,np.eye(4)):
            delta[a]=d
    ego=delta.get("ego",np.eye(4))
    shift=anchor(ego,offset)
    motions={ctx.tags[a]:anchor(d,offset) for a,d in delta.items() if a!="ego"}
    views={}
    rt=ctx.rt
    rgb_images={}
    rig_error=0.
    camera_error=0.
    with gpu._LOCK,rt.torch.no_grad():
        for k,name in enumerate(na.g.CAMS):
            short=name[4:].lower()
            camera,K,base=ctx.rig._physical(i,name)
            pose=ego@base
            rig_error=max(rig_error,float(np.max(abs(np.linalg.inv(ego)@pose-base))))
            expected=pose.copy()
            expected[:3,3]+=gpu.OFFSET-offset
            expected=rt.model_from_map@expected
            expected[:3,:3]/=rt.b.scale
            bank=rt.b.bank
            enabled=bank.pose(camera.timestamp)[2]
            check(all(bool(enabled[bank.index[x]]) for x in motions),"Actor disabled at exposure")
            exposure=Exposure(rt,camera)
            actual=gpu._array(exposure._camera(shift).c2w)
            camera_error=max(camera_error,float(np.max(abs(actual-expected))))
            check(camera_error<3e-5 and rig_error<1e-8,"Exposure pose mismatch")
            out=exposure._query(shift,motions,set(),None)
            rgb=out["rgb"]
            gold_error=None
            if not delta:
                gold_error=int(np.max(abs(rgb.astype(int)-ctx.rig.native.gold(i,k))))
                check(gold_error==0,"Original RGB mismatch raw%03d %s: %d"%(i,name,gold_error))
            owner=out["owner"]
            counts={};rects={}
            for a,t in ctx.tags.items():
                y,x=np.where(owner==t)
                counts[a]=int(len(x))
                rects[a]=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None
            view=ctx.rig.native.views[i,name]
            path=dst/(short+".png")
            views[short]=dict(path=str(path),K=K.tolist(),T_map_camera=pose.tolist(),
                exposure_s=view["timestamp_s"],exposure_offset_ms=view["exposure_offset_ms"],
                owner_px=counts,owner_boxes=rects,depth_sha256=digest(out["depth"]),
                shadow_sha256=digest(exposure.last_shadow),owner_sha256=digest(owner),
                rgb_sha256=digest(rgb),gold_max_error=gold_error)
            rgb_images[short]=rgb
    for key,meta in views.items():
        path=Path(meta["path"])
        if not path.exists():
            tmp=path.with_suffix(".%s.tmp"%os.getpid())
            Image.fromarray(rgb_images[key]).save(tmp,format="PNG",compress_level=1)
            tmp.replace(path)
        with Image.open(path) as m:
            check(m.size==(480,320) and m.mode=="RGB" and digest(np.array(m))==meta["rgb_sha256"],
                  "Stale output or failed decoding")
        meta["sha256"]=gpu._sha(path)
    result=dict(ok=True,raw=i,checkpoint=gpu.SHA,timestamp_us=row["timestamp_us"],
                views=views,actors=req["actors"],edited=sorted(delta),
                renderer="native_35k_gpu",diffusion=False,
                rig_error=rig_error,camera_error=camera_error)
    receipt=dst/"sensor.json"
    if receipt.exists():
        check(gpu._read(receipt)==result,"Destination bound to a different observation")
    else:
        tmp=receipt.with_suffix(".%s.tmp"%os.getpid())
        tmp.write_text(json.dumps(result,allow_nan=False,sort_keys=True)+"\n")
        tmp.replace(receipt)
    return dict(result,receipt_sha256=gpu._sha(receipt),seconds=time.perf_counter()-tic,
                peak_bytes=rt.torch.cuda.max_memory_allocated())


if __name__=="__main__":
    # Preserve JSONL even when the native runtime prints from C++.
    pipe=os.fdopen(os.dup(1),"w",buffering=1)
    os.dup2(2,1)
    ctx=init()
    for line in sys.stdin:
        try:
            ans=render(ctx,json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            ans=dict(ok=False,error=str(exc))
        print(json.dumps(ans,allow_nan=False),file=pipe,flush=True)
