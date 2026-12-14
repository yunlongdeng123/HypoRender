"""Audit all raw times of a single, shared a3 deletion. Full-resolution arrays stay on AutoDL."""
import argparse
from pathlib import Path
import json
import numpy as np
import schedule as s
import gpu_review as review
import native_adapter as adapter
from schedule import require, sha, CAM

def intervals(times):
    runs=[]
    for t in times:
        if not runs or runs[-1][1]+1!=t:
            runs.append([t,t])
        else:
            runs[-1][1]=t
    return runs

def run(root):
    root=root.resolve(strict=True)
    done,indices,_=review.header(root)
    scene=adapter.check()
    case="delete_a3"
    require(done["case"]==case and not done["probe"] and indices==list(range(199))
            and scene["checkpoint"]==s.MODEL and scene==review.read(s.CHECKS/"ready.json")["binding"],
            "Expected a full verified a3 run")
    source={(v["raw"],v["camera"]):v for v in adapter.source_views()}
    _,origins,key=adapter.rig._bind(adapter.rig._read(adapter.CHECKS))
    require(key==scene["camera_fingerprint"] and len(source)==597,"Camera identity")
    plans=s.load()
    summary=review.read(root/"review/review.json")
    require(summary["native_sha256"]==sha(root/"complete.json") and summary["verified"]
            and summary["case"]==case and not summary["recam"] and summary["probe_replay_matches"]==18
            and [(m["camera"],m["raw"]) for m in summary["rows"]]==[(c,i) for c in CAM for i in indices],
            "Native review mismatch")
    data={(m["camera"],m["raw"]):m for m in summary["rows"]}
    tag=str(adapter._catalog()["a3"])
    rows={}
    for cam in CAM:
        f=root/"native"/case/cam/"complete.json"
        require(sha(f)==done["receipts"][cam],"Changed camera")
        rows[cam]=review.read(f)["rows"]
    pairs=[]
    for i in indices:
        state=plans[case][i]
        require(state["a3_active"] is False and s.edit(plans,case,i)==dict(
                delete="a3",ego_delta=[0]*3,a9_delta=[0]*3),"Wrong physical intervention")
        pair=dict(raw=i,timestamp_us=state["timestamp_us"],a3_active=False)
        for cam in CAM:
            r=rows[cam][i]
            v=source[i,"CAM_"+cam.upper()]
            m=data[cam,i]
            T=np.array(v["T_source_world_from_camera"],float)
            T[:3,3]+=origins[i]
            K=np.array(v["K"],float)
            K[:2,2]-=.5
            require(v["frame_timestamp_us"]==pair["timestamp_us"] and abs(v["model_timestamp"]-r["exposure"])<1e-7
                    and np.allclose(T,r["camera"],rtol=0,atol=1e-8) and np.allclose(K,r["K"],rtol=0,atol=1e-8)
                    and r["raw"]==i and r["edit"]==dict(actor="a3",remove=True) and r["gold_error"]==0
                    and m["a3_pixels"]==r["target"][tag]["n"]==0 and m["changed"]==r["changed"]
                    and m["log_a3_pixels"]==r["source"][tag]["n"],"Camera, identity or exposure mismatch")
            pair[cam]=dict(before=m["log_a3_pixels"],after=0,changed=m["changed"],offset_ms=v["exposure_offset_ms"])
        pairs.append(pair)
    deltas=[x["front_right"]["offset_ms"]-x["front"]["offset_ms"] for x in pairs]
    overlap=[r["raw"] for r in pairs if all(r[c]["before"] for c in ("front","front_right"))]
    require(set([70,80,90])<=set(overlap) and len(set(x["timestamp_us"] for x in pairs))==199,"No handoff")
    return dict(verified=True,case=case,checkpoint=s.MODEL,paired_frames=len(pairs),physical_delete=True,
                native_sha256=summary["native_sha256"],review_sha256=sha(root/"review/review.json"),
                rig=key,exposure_delta_ms=[min(deltas),max(deltas)],script=sha(__file__),
                original_visible={c:intervals([r["raw"] for r in pairs if r[c]["before"]]) for c in CAM},
                changed={c:intervals([r["raw"] for r in pairs if r[c]["changed"]]) for c in CAM},
                originally_visible_in_both=intervals(overlap),remaining_a3_pixels=0,
                diffusion_calls=0,pairs=pairs)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    print(json.dumps(run(p.parse_args().run),allow_nan=False,separators=(",",":")))
