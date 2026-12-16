"""R16 overlap-only pilot using the frozen A7 deletion and per-camera 35K rays."""
import os
import sys

import cv2
import numpy as np

import full_a7_audit as raw
import full_overlap_refine_core as core
from full_a7_audit import (CAM, CANVAS, CASE, COUNT, FRONT, HERE, MODEL, NATIVE,
                           SEAM, digest, png, read, require, sha, visual)
from full_overlap_refine_core import TIMES, VERSION, immutable, tri_align

BASE = raw.TRI / VERSION
ORIGINAL = "02389b9b56793eeb7b0a44439559fcef7a9c1ab309ea6cce4d4f68a49f5da63e"
METHOD = "8b573db07ba99172b85ce7ffa14cd2a59419ab1d7f3cbfa4cc4a6b50fbd481c9"


def settings():
    data = raw.Observations(review_only=True)
    r = read(raw.AUDIT,ORIGINAL)
    require(data.audit==r and r["first_of_second"]==SEAM and r["timestamp_us"]==data.release.scene.stamps
            and r["deleted"]==["a7"] and r["scene_sha256"]==data.release.scene.identity
            and r["gate_sha256"]==data.release.stream["gate_sha256"] and sha(core.__file__)==METHOD
            and all(sha((HERE/"full_state02" if k=="full_state.py" else HERE)/k)==h
                    for k,h in r["code"].items()),"A7 raw evidence changed")
    pins = dict(case=CASE,raw_audit_sha256=ORIGINAL,manifest_sha256=r["manifest_sha256"],
                stream_sha256=r["stream_sha256"],states_sha256=r["states_sha256"],checkpoint=MODEL,
                first_of_second=SEAM,limits=visual.LIMITS,version=VERSION,code=METHOD,
                adapter=sha(__file__),taper=sha(tri_align.__file__),opencv=cv2.__version__,
                method="same exposure deleted 35K native, per-camera reversible flow, soft three-band residual",
                center_columns=[core.STRIP,CANVAS[0]-core.STRIP-1],training_updates=0,offline_only=True)
    require(BASE.resolve()==BASE and raw.ROOT.resolve(strict=True)==raw.ROOT, "Wrong experiment path")
    return data.release,r,pins


def view(stream,i):
    # Preserve all original identity, dual-window, owner and timestamp checks.
    info,key = raw.Camera.frame(stream,i)
    release,cam = stream.release,stream.cam
    v = release.rows[i]["views"][cam]
    target = raw.processed(raw.image(v["native"],NATIVE))
    owner = raw.processed(raw.owner_view(v),True)
    joined = release.output[cam][i]
    rgb = png(joined["path"],joined["sha256"])
    require(digest(rgb.tobytes())==key and np.array_equal(visual.half(target),info["native"])
            and np.array_equal(owner[1::2,1::2],info["owner"]), "Changed joined exposure")
    peers = visual.SIDES if cam==FRONT else [FRONT]
    other = [release.calibration(i,k) for k in peers]
    z,stats = core.correct(info,other,owner,target,rgb)
    return info,rgb,z,stats


def compact(i,m):
    return [i,m["matches"],*[m.get("all",{}).get(k) for k in ("native","source","output","excess")],
            *[m.get(t,{}).get(k) for t in ("static","dynamic") for k in ("n","excess")]]


def trial(stage):
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and stage in TIMES, "CPU pilots only")
    release,r,pins = settings()
    BASE.mkdir(exist_ok=True)
    immutable(BASE/"binding.json",pins)
    old = {x["raw"]:x for x in core.check_trial(BASE,"four")} if stage=="clip" else {}
    streams = {c:raw.Camera(release,c) for c in CAM}
    rows = []
    for i in TIMES[stage]:
        release.world(i)
        selected = {c:view(streams[c],i) for c in CAM}
        views = {c:v[0] for c,v in selected.items()}
        before,after = [tri_align.score(views,{c:v[j] for c,v in selected.items()}) for j in (1,2)]
        for side in visual.SIDES:
            require(compact(i,before[side])==r["pairs"][side]["rows"][i],"Different original pair")
        row = dict(raw=i,before=before,after=after,detail={k:x[3] for k,x in selected.items()},
                   pixels={k:digest(x[2].tobytes()) for k,x in selected.items()})
        require(i not in old or old[i]==row, "Pilot mismatch")
        rows.append(row)
        print(i,[(c,before[c]["all"]["output"],after[c]["all"]["output"],after[c]["errors"])
                 for c in visual.SIDES],flush=True)
    result = dict(stage=stage,verified=True,case=CASE,binding=sha(BASE/"binding.json"),rows=rows,
                  scope="Cross-view pilot only. No final temporal or playback acceptance.",
                  flagged={k:sum(bool(x["errors"]) for y in rows for x in y[k].values()) for k in ("before","after")})
    immutable(BASE/(stage+".json"),result)
    print(stage,result["flagged"],flush=True)


if __name__=="__main__":
    trial(sys.argv[1])
