"""Bind the verified unedited three-camera ReCam baseline to the local viewer."""
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from schedule import CHECKS, CAM, MODEL, require, sha

PAGE=CHECKS.parent/"gpu"
SOURCE=PAGE.parents[2]/"S1_front3_recam199_20261211"


def link():
    manifest=SOURCE/"manifest.json"
    audit=SOURCE/"checks/three_camera_597_validation.json"
    doc,proof=[json.loads(p.read_bytes()) for p in (manifest,audit)]
    plan=doc["contract"]
    require(plan["selected_step"]==35000 and plan["checkpoint_sha256"]==MODEL and
            plan["raw_range"]==[0,198] and plan["fps"]==10 and tuple(plan["cameras"])==CAM and
            plan["recam_windows"]==[[0,120],[78,198]] and plan["donor_cut_raw"]==99
            and plan["offset_m"]==0 and plan["blend"] is False and proof["status"]=="PASSED" and
            proof["output_frames"]==597 and proof["windows"]==6 and proof["steps_per_window"]==50,
            "Foreign comparison")
    result=dict(case="keep",checkpoint=MODEL,raw=[0,198],source="actual",condition="35K",offset_m=0,
                cut=99,frames=199,fps=10,windows=plan["recam_windows"],steps=proof["steps_per_window"],
                original=SOURCE.name,manifest_sha256=sha(manifest),audit_sha256=sha(audit),streams={})
    for cam in CAM:
        entry,=[i for i in proof["checks"] if i["camera"]==cam]
        route,=[i for i in doc["complete_routes"] if i["camera"]==cam and i["route"]=="keep"]
        v=entry["video"]
        source="media/keep/CAM_"+cam.upper()+"/result_199_10hz.mp4"
        require(v in doc["artifacts"] and v["camera"]==cam and v["stage"]=="recam" and v["file"]==source
                and entry["frames"]==v["frames"]==199 and entry["fps"]==v["fps"]==10
                and entry["seam"]["cut_between_raw"]==[98,99] and entry["overlap_frames"]==43,
                "Wrong unedited video")
        src=(SOURCE/source).resolve(strict=True)
        dest=(PAGE/"media").resolve(strict=True)/("unedited_"+cam+"_recam.mp4")
        require(src.drive.upper()==dest.drive.upper()=="D:" and src.stat().st_size==v["bytes"]
                and sha(src)==v["sha256"] and dest.resolve()==dest,"Changed baseline")
        info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
            "stream=width,height,time_base:frame=best_effort_timestamp","-of","json",str(src)]))
        stream,=info["streams"]
        pts=[int(f["best_effort_timestamp"]) for f in info["frames"]]
        require([n*Fraction(stream["time_base"]) for n in pts]==[Fraction(i,10) for i in range(199)]
                and (stream["width"],stream["height"])==(832,480),"Wrong baseline timestamps")
        if not dest.exists():
            os.link(src,dest)
        require(sha(dest)==sha(src),"Changed local video")
        result["streams"][cam]=dict(v,file=dest.name,original=source,width=832,height=480,method="recam",
            receipt_sha256=route["receipt_sha256"],pts_verified=len(pts))
    target=PAGE/"checks/tri_reference.json"
    body=(json.dumps(result,ensure_ascii=False,indent=1)+"\n").encode()
    if target.exists():
        require(target.read_bytes()==body,"Existing baseline changed")
    else:
        target.write_bytes(body)
    print(target,sha(target))


if __name__=="__main__":
    link()
