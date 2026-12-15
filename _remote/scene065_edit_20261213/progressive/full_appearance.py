"""Left-view R04 pole, exposure, zero-offset identity and temporal diagnostics on full frames."""
from pathlib import Path
import sys
import numpy as np
from tri_audit import processed,Scene,read,sha,png,require,MODEL,NATIVE
from tri_run import immutable,HERE
import lateral_assess as pole
import lateral_eval as ev

CAM="front_left"
def compare(case,phase):
    require(case in ("right025","right10") and phase in ("native","source","release"),"Unknown experiment")
    root=HERE/("full_"+case+"_01")
    folder=root/"native"/case/CAM
    native=read(folder/"complete.json")
    scene=Scene("right025")
    require(read(root/"complete.json")["receipts"][CAM]==sha(folder/"complete.json"),"Original")
    full=root/"tri"/CAM
    cond=read(full/"conditions.json")
    variants={}
    src=root/"source"/case/CAM/"complete.json"
    if phase!="native":
        require(sha(src)==read(root/"turbo/full.json")["cameras"][CAM]["sha256"],"Turbo rows")
        variants["source"]=[r["source"] for r in read(src)["rows"]]
    if phase=="release":
        variants["raw"]=read(root/"outputs"/case/(CAM+".json"),read(full/"stream.json")["joined_sha256"])["rows"]
        if (root/"tri/align04/audit.json").exists():
            report=read(root/"tri/align04/audit.json")
            variants["aligned"]=read(root/"tri"/"align04"/CAM/"frames.json",report["aligned"][CAM])["rows"]
    if case=="right025":
        old=HERE/"gpu_runs/right025_full01"
        variants["old"]=read(old/"outputs"/case/(CAM+".json"),read(old/"tri"/CAM/"stream.json")["joined_sha256"])["rows"]
    metrics={}
    prior={}
    marks={}
    actors={}
    baseline={}
    for st in (0,78):
        baseline[st]=ev.baseline(CAM,st)
    for i in range(199):
        st=0 if i<99 else 78
        p,b,_=baseline[st]
        origin=p["rows"][i-st]
        photo=ev.rgb(origin["source"])
        zero=ev.rgb(origin["condition"])
        result=ev.rgb(b["frames"][i-st])
        target=ev.rgb(cond["frames"][i])
        back=i<=20 or i>=96
        require(np.array_equal(target,zero)==back,"Native cut")
        images=dict(photo=photo,original=zero,unedited=result,target=target)
        images.update({k:png(rows[i]["path"],rows[i]["sha256"]) for k,rows in variants.items()})
        if "source" in images:require(back==np.array_equal(images["source"],photo),"Wrong restored exposure")
        if 54<=i<=58:
            tracks={}
            for k,y in images.items():
                moved=k not in ("photo","original","unedited")
                expected=pole.ROI[i]+(10 if not moved else (-61 if case=="right10" else -10))
                trace=pole.tracks(y,max(65,expected))
                stat=pole.morphology(trace)
                tracks[k]={key:stat[key] for key in ("x_px","width_px","reliable","step_px","p95_px","gap_px","coverage")}
            for k,item in tracks.items():
                anchors=[tracks[j] for j in ("target","original","unedited")]
                if item["reliable"] and all(x["reliable"] for x in anchors):
                    dst,org,base=(a["x_px"] for a in anchors)
                    item.update(target_error_px=pole.rnd(abs(item["x_px"]-dst)),
                               shift_fraction=pole.rnd((item["x_px"]-base)/(dst-org)) if abs(dst-org)>4 else None)
            marks[str(i)]=tracks
        if i==145:
            row=native["rows"][i]
            owner=processed(png(folder/"raw145/owner.png",row["files"]["owner.png"],True,NATIVE),True)
            for name in ("a10","a1"):
                mask=owner==scene.owner_ids[name]
                require(mask.sum()>80,"Unobserved "+name)
                actors[name]={k:ev.actor(v,photo,mask) for k,v in images.items()}
        for k,y in images.items():
            chosen=metrics.setdefault(k,dict(zero=[],tail=[],transition={},moving=[]))
            if back:chosen["zero"].append(ev.mae(y,photo))
            if i>=121:chosen["tail"].append(ev.mae(y,result))
            if i and 20<i<=96:chosen["moving"].append(ev.mae(y,prior[k]))
            if i in (20,21,22,94,95,96,97,98,99,100,120,121):chosen["transition"][str(i)]=ev.mae(y,prior[k])
            prior[k]=y
    summaries={}
    for k,r in metrics.items():
        summaries[k]=dict(zero_photo_mae=ev.median(r["zero"]),tail_keep_mae=ev.median(r["tail"]),
            moving_frame_delta=ev.median(r["moving"]),transition=r["transition"])
    data=dict(verified=True,case=case,phase=phase,checkpoint=MODEL,raws=199,cam=CAM,native=sha(folder/"complete.json"),
         source=sha(src) if "source" in variants else None,code=sha(__file__),anchors=marks,raw145=actors,
         original_windows=[baseline[i][-1] for i in (0,78)],metrics=summaries,visual_acceptance=None,
         scope="Full-frame left camera. Pole from native target coordinate, no shifted photo truth. Owner masks at original pose only. MAE in uint8 RGB. Tail compares raw121-198 with unedited ReCam.")
    immutable(root/"display"/("appearance_"+phase+".json"),data)
    print(case,phase,"pole",marks["58"]["target"],"a10",actors["a10"]["target"],flush=True)
if __name__=="__main__":
    for case in sys.argv[2:]:compare(case,sys.argv[1])
