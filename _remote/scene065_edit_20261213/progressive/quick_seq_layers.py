"""Locate displacement drift before vs after ReCam, on the exact same crop as the 17-frame score."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import quick_seq_score as s
from tri_observation import read,sha,require
from tri_run import HERE,save,MODEL

def evaluate(root):
    score=read(root/"score.json")
    release=read(root/"complete.json",score["complete_sha256"])
    require(score["verified"] and release["checkpoint"]==MODEL and len(score["rows"])==17,"Short sequence binding")
    images={(f["raw"],f["role"]):f for f in release["files"] if f["stage"]=="inputs"}
    previous=None
    rows=[]
    full=[]
    for (i,inputs),post in zip(s.load(root),score["rows"]):
        require(post["raw"]==i,"Alignment")
        for method in s.ALL:
            item=images[i,method]
            inputs[method]=s.png(root/item["file"],item["sha256"],size=s.BOX[2:])
        row=s.row_metrics(i,inputs,previous)
        previous=inputs
        rows.append(row)
        if i not in s.shaft.ROI:continue
        source=s.q.bindings(i)["reference"]
        base=s.ev.rgb(source["condition"])
        target=s.ev.rgb(s.q.bindings(i)["actual"]["condition"])
        static,=[r for r in read(HERE/"quick_qwen_clip01/composite/complete.json",release["composition"])["rows"] if r["raw"]==i]
        img=s.ev.rgb(static["source"])
        summary={"raw":i}
        for name,photo in (("original",base),("target",target),("qwen",img)):
            track=s.shaft.tracks(photo,s.shaft.ROI[i])
            summary[name]=s.shaft.morphology(track)
        full.append(summary)
    brief={}
    for label,block in (("inputs",rows),("outputs",score["rows"])):
        brief[label]={}
        for role in s.ROLES:
            t=[r[role] for r in block]
            good=[v["motion"] for v in t if v["motion"]["reliable"]]
            poles=[v["pole"] for v in t if v["pole"] and v["pole"]["reliable"]]
            brief[label][role]=dict(detail_error=s.med(v["detail_error"] for v in t),
               aligned_mae=s.med(v["flicker_mae"] for v in t),supported_motion=len(good),
               motion=s.med(v["retention"] for v in good),tracked_poles=len(poles),
               pole_error=s.med(v["target_error_px"] for v in poles),
               pole_shape=s.med(v["p95_px"] for v in poles),
               raw058_pole_error=t[10]["pole"]["target_error_px"])
    report=dict(test_sha256=sha(root/"score.json"),script_sha256=sha(__file__),verified=True,summary=brief,
         pre_recam_full_shaft=full,inputs=rows,raw=s.IDS,region=s.BOX)
    save(root/"layer_effect.json",report)
    print(brief)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    evaluate(parser.parse_args().root)
