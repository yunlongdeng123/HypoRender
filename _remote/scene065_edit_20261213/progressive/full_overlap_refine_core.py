"""CPU only. ReCam overlap refinement on matching 35K rays.

No peer RGB, other times, release flags or Qwen source enter refine().
The original source is still decoded and tested by the unmodified audit.
"""
from pathlib import Path
import os

import cv2
import numpy as np

import full_audit
import tri_align
import tri_audit
from tri_audit import CAM, COUNT, MODEL, png, processed, read, require, sha, proof, digest, visual
from tri_run import HERE, immutable

VERSION = "overlap01"
RUNS = ("full_right10_01", "full_right025_01", "full_guard01")
TIMES = {"four": [39,58,77,145], "clip": list(range(48,65))}
STRIP = 204
cv2.setNumThreads(1)


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0,0), sigma)


def band(x, bound):
    # Soft vector norm, preserving the hue of each residual.
    return x / np.sqrt(1. + np.max(np.square(x/bound), axis=2, keepdims=True))


def refine(render, recam, owner, weight):
    """Same-exposure registration, three frequency bands, continuous taper."""
    a, b = render.astype("f"), recam.astype("f")
    va, vb = [blur(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),1.25) for x in (render,recam)]
    def flow(x,y):
        return cv2.calcOpticalFlowFarneback(x,y,None,.5,3,29,4,7,1.5,0)
    f = blur(flow(va,vb),2.5)
    g = blur(flow(vb,va),2.5)
    v,u = np.indices(va.shape, dtype=np.float32)
    x,y = u+f[:,:,0],v+f[:,:,1]
    def remap(array, method=cv2.INTER_LINEAR):
        return cv2.remap(array,x,y,method,borderMode=cv2.BORDER_REPLICATE)
    # Reject cross-owner, non-invertible, large or unobserved displacements.
    ok = (x>=0)&(y>=0)&(x<=u.max())&(y<=v.max())&(remap(owner,cv2.INTER_NEAREST)==owner)
    trust = tri_align.smooth((3.-np.linalg.norm(f+remap(g),axis=2))/2.5)
    trust *= tri_align.smooth((14.-np.linalg.norm(f,axis=2))/5.)*ok
    sample = remap(b)
    def err(image):
        return blur(np.abs(image-a).mean(2),4.)
    gain = tri_align.smooth((err(b)-err(sample)-.25)/3.)
    registered = b + (gain*trust)[:,:,None]*(sample-b)
    residual = registered-a
    coarse = blur(residual,7.)
    detail = residual-blur(residual,1.65)
    mid = residual-detail-coarse
    # Only low spatial frequencies are strongly anchored. Keep fine detail
    # with a softer bound at unsupported sharp edges to suppress double edges.
    appearance = band(coarse,5.) + band(mid,8.) + band(detail,20.)
    # Always retain a direct share of raw ReCam, including at the image border.
    return b + (.93*weight[:,:,None])*(a+appearance-b)


def correct(view, peers, owner, target, recam):
    mask = np.maximum.reduce([tri_align.taper(view,other) for other in peers])
    require(not mask[:,STRIP:-STRIP].any() and mask.max()>.95,"Unexpected overlap geometry")
    revised = recam.copy()
    for strip in (slice(0,STRIP),slice(-STRIP,None)):
        if mask[:,strip].max()>0:
            val = refine(target[:,strip],recam[:,strip],owner[:,strip],mask[:,strip])
            require(np.isfinite(val).all(),"Invalid RGB")
            revised[:,strip] = np.rint(val).clip(0,255).astype("uint8")
    outside = mask==0
    core = mask>.95
    require(np.array_equal(revised[outside],recam[outside]) and
            np.array_equal(revised[:,STRIP:-STRIP],recam[:,STRIP:-STRIP]),"Changed center")
    require(core.sum()>5000 and not np.array_equal(revised[core],target[core]),"Copied 35K")
    def high(a):
        q=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype("f")
        return float(np.abs(q-blur(q,1.1))[core].mean())
    stats = dict(core_pixels=int(core.sum()),unchanged_pixels=int(outside.sum()),
                 center_changes=0,core_mae_to_recam=float(np.abs(revised[core].astype("f")-recam[core]).mean()),
                 core_mae_to_target=float(np.abs(revised[core].astype("f")-target[core]).mean()),
                 core_high_frequency_native=high(target),core_high_frequency_original=high(recam),
                 core_high_frequency_result=high(revised))
    return revised, stats


def provider(run):
    require(run in RUNS,"Unknown run")
    if run=="full_guard01":
        import full_guard_audit
        return full_guard_audit
    return full_audit


def settings(run):
    root=HERE/run
    api=provider(run)
    require(root.resolve(strict=True)==root and (root/"tri").resolve(strict=True)==root/"tri","Wrong directory")
    parent=root/"tri/audit.json"
    sig=sha(parent)
    raw=read(parent,sig)
    require(raw["verified"] and raw["run"]==run and raw["frames"]==COUNT and raw["images"]==3*COUNT and
            raw["cameras"]==list(CAM) and raw["checkpoint"]==MODEL and raw["first_of_second"]==99 and
            raw["offline_only"] and not raw["causal"] and raw["limits"]==visual.LIMITS and
            all(sha(HERE/k)==v for k,v in raw["code"].items()),"Changed raw audit or thresholds")
    pins=dict(raw_audit_sha256=sig,case=raw["case"],streams=raw["streams"],checkpoint=MODEL,
              states_sha256=raw["states_sha256"],code=sha(__file__),taper=sha(tri_align.__file__),
              limits=visual.LIMITS,version=VERSION,first_of_second=99,opencv=cv2.__version__,
              method="same exposure 35K condition, per-camera reversible flow, soft three-band residual",
              center_columns=[STRIP,831-STRIP],training_updates=0,offline_only=True)
    return root,api,raw,pins


def view(streams,cam,i):
    c=streams[cam]
    info=c.frame(i) if not hasattr(c,"read_raw") else c.read_raw(i)
    start=0 if i<99 else 78
    original,outputs=c.windows[start]
    cond=original[i-start]["condition"]
    output=outputs[i-start]
    target=png(cond["path"],cond["sha256"])
    recam=png(output["path"],output["sha256"])
    require(np.array_equal(visual.half(target),info["native"]) and digest(recam.tobytes())==c.outputs[-1],
            "Changed condition or joined frame")
    owner=processed(png(c.folder/f"raw{i:03d}/owner.png",c.native[i]["files"]["owner.png"],
                        owner=True,size=tri_audit.NATIVE),True)
    peers=visual.SIDES if cam=="front" else ["front"]
    other=[c.scene.calibration(i,k,streams[k].native[i]) for k in peers]
    result,metrics=correct(info,other,owner,target,recam)
    return info,recam,result,metrics


def trial(run,stage):
    root,api,raw,pins=settings(run)
    base=root/"tri"/VERSION
    base.mkdir(exist_ok=True)
    require(base.resolve()==base,"Wrong experiment path")
    immutable(base/"binding.json",pins)
    if stage=="clip":
        check_trial(base,"four")
    done,scene=api.checks(root)
    require(proof(scene.state_sha)==raw["states_sha256"],"World mismatch")
    streams={cam:api.Camera(root,scene,cam,done) for cam in CAM}
    require(raw["streams"]=={k:z.digest for k,z in streams.items()},"Unbound stream")
    rows=[]
    for i in TIMES[stage]:
        selected={k:view(streams,k,i) for k in CAM}
        original={k:x[0] for k,x in selected.items()}
        output={k:x[2] for k,x in selected.items()}
        a=tri_align.score(original,{k:x[1] for k,x in selected.items()})
        b=tri_align.score(original,output)
        for k in visual.SIDES:
            require(dict(raw=i,**{q:r for q,r in a[k].items() if q!="errors"})==raw["pairs"][k]["rows"][i],
                    "Raw overlap replay drift")
        rows.append(dict(raw=i,before=a,after=b,detail={k:x[3] for k,x in selected.items()},
                         pixels={k:digest(v.tobytes()) for k,v in output.items()}))
        print(i,[(k,a[k]["all"]["output"],b[k]["all"]["output"],b[k]["errors"]) for k in visual.SIDES],
              flush=True)
    result=dict(stage=stage,verified=True,case=raw["case"],binding=sha(base/"binding.json"),rows=rows,
                scope="Cross-view pilot. Full timing, seam, MP4 and readback require 199 frames.",
                flagged={p:sum(bool(v["errors"]) for r in rows for v in r[p].values()) for p in ["before","after"]})
    immutable(base/(stage+".json"),result)
    print(stage,result["flagged"],flush=True)


def check_trial(base,stage):
    data=read(base/(stage+".json"))
    require(data["stage"]==stage and data["verified"] and data["binding"]==sha(base/"binding.json")
            and [r["raw"] for r in data["rows"]]==TIMES[stage],"Missing or changed pilot")
    return data["rows"]


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("run",choices=RUNS)
    p.add_argument("stage",choices=tuple(TIMES))
    args=p.parse_args()
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    trial(args.run,args.stage)
