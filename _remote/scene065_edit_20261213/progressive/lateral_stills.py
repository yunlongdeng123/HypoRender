"""Export two native-size source/target comparisons without re-encoding the inputs."""
from pathlib import Path
import argparse
import shutil
import numpy as np
import cv2
from lateral_eval import baseline,rgb,read,sha,require,png,save,HERE,MODEL,mae
from lateral_quality import _pole


def collect(stage,top):
    cam="front_left"
    case="right025"
    base=HERE/"gpu_runs"/(case+"_full01")/"tri"
    prior=read(base/cam/"stream.json")
    corrected=read(base/"align04"/cam/"frames.json")
    proof=read(base/"align04/audit.json")
    require(proof["accepted"] and proof["case"]==case and proof["checkpoint"]==MODEL,"Alignment evidence")
    out=top/"review"
    out.mkdir(exist_ok=True,parents=True)
    items=[]
    for i,st in [(58,0),(145,78)]:
        j=i-st
        pair,ref,_=baseline(cam,st)
        w,=[w for w in prior["windows"] if w["start"]==st]
        native=read(w["pair"],w["pair_sha256"])["rows"][j]
        original=read(w["receipt"],w["receipt_sha256"])["frames"][j]
        aligned=corrected["rows"][i]
        p=pair["rows"][j]
        require(aligned["raw"]==native["raw"]==p["raw"]==i,"Frame drift")
        if stage=='control':
            samples={"source":p["source"],"render0":p["condition"],"keep":ref["frames"][j],
                      "render":native["condition"],"original":original,"aligned":aligned}
        else:
            root=top/case/cam/str(st)
            complete=root/"formal/complete.json"
            if not complete.exists():
                continue
            res=read(complete)
            inputs=read(root/"pair.json",res["identity"]["pair_sha256"])
            if stage=="warp":
                require(inputs["warp_sha256"]==sha(top/case/cam/"complete.json") and
                        inputs["rows"][j]["source"]==read(top/case/cam/"complete.json")["rows"][i]["source"],
                        "Unverified reprojected source")
            if stage=="dynamic":
                logs=read(root/"formal/pose.json")
                require(logs["verified"] and logs["effective_poses"]==[logs["key"]]*50 and
                        logs["sha256"]==sha(complete),"Camera mismatch")
            require(res["finite_model_outputs"]==res["identity"]["steps"]==50 and
                    res["phase"]=="formal" and res["identity"]["seed"]==0 and
                    (stage=="warp" or inputs["rows"][j]["source"]==p["source"]) and
                    inputs["rows"][j]["raw"]==i and inputs["edited_pair_sha256"]==w["pair_sha256"],
                    "Unexpected sample")
            samples={stage:res["frames"][j]}
        for label,src in samples.items():
            x=rgb(src) if "rgb_sha256" in src else png(src["path"],src["sha256"])
            require(x.shape==(480,832,3),"Size")
            seq=out/f"{label}_{i:03d}.png"
            if not seq.is_file():shutil.copyfile(src["path"],seq)
            require(sha(seq)==src["sha256"],"Conflicting still")
            obj=dict(file=seq.name,sha256=src["sha256"],raw=i,role=label,bytes=seq.stat().st_size)
            if i==58:
                obj["pole"]=_pole(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY))
            else:
                obj["mae_photo"]=mae(x,rgb(p["source"]))
            items.append(obj)
    require(items,"No frames")
    save(out/(stage+"_"+str(len(items))+".json"),dict(verified=True,code=sha(__file__),case=case,
            camera=cam,checkpoint=MODEL,alignment=proof["registration"],items=items))
    for row in items:
        print(row["file"],round((row.get("pole") or {}).get("x_px",row.get("mae_photo",0)),2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["control","actual","surface","dynamic","warp"])
    p.add_argument("top",type=Path)
    a=p.parse_args()
    collect(a.stage,a.top.resolve())
