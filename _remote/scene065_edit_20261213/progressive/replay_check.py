"""Validate an isolated native replay after a GPU/container change."""
import argparse
import json
from pathlib import Path
import re

from schedule import HERE, CAM, MODEL, require, sha


def read(path):
    return json.loads(path.read_bytes())


def same_native(a,b):
    """Native GPU metrics and video input hashes must match the earlier review."""
    require(not a["recam"] and b["recam"] and a["case"]==b["case"], "Expected one new ReCam review")
    for x in (a,b):
        require(x["verified"] and x["checkpoint"]==MODEL and x["training"]==0 and not x["probe"]
                and x["frames"]==199 and x["fps"]==10 and len(x["rows"])==597, "Not a full native run")
    def videos(d):
        return {v["camera"]:(v["input_rgb_sha256"],v["sha256"]) for v in d["videos"]
                if v["method"]=="native" and v["case"]==d["case"]}
    require(set(videos(a))==set(CAM) and videos(a)==videos(b), "Native video mismatch after restart")
    require(a["rows"]==[{k:v for k,v in r.items() if k!="recam_mae_prev"} for r in b["rows"]],
            "Native metrics changed after restart")


def current(folder,case):
    candidates=sorted(folder.glob(case+"_full[0-9]*.json"))
    if not candidates:
        return None
    require(candidates[0].name==case+"_full01.json" and len(candidates)<=2,"Unexpected replay list")
    if len(candidates)==2:
        same_native(*(read(p) for p in candidates))
    return candidates[-1]


def replay(case, run):
    import capture
    require(case in capture.KEYS and case!="delete_a3"
            and re.fullmatch(re.escape(case)+r"_full[0-9]{2}",run), "Wrong case")
    src=capture.path_for(case+"_full01")
    dst=capture.path_for(run)
    require(src!=dst and not (src/"recam_complete.json").exists(), "Preserve finished work")
    original=capture.manifest(src,case,False)
    reproduced=capture.manifest(dst,case,False)
    before,after=[read(d/"binding.json") for d in (src,dst)]
    require(before["previous"]==after["previous"] and before["ready"]==after["ready"],
            "Different reviewed probes or renderer")
    require(after["container"]==Path("/proc/1/stat").read_text().split()[21]
            and after["hardware"]==capture.q.device(idle=True), "Replay must use current GPU")
    for cam in CAM:
        old,new=[read(d/"native"/case/cam/"complete.json") for d in (src,dst)]
        require(old["rows"]==new["rows"] and len(new["rows"])==199, "Changed frames in "+cam)
    return dict(verified=True,case=case,run=run,checkpoint=MODEL,original=original,replay=reproduced,
                same_native=597,script=sha(__file__),requires_new_smoke=True,
                boot_changed=before["container"]!=after["container"],
                gpu_changed=before["hardware"]!=after["hardware"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("run")
    a=p.parse_args()
    print(json.dumps(replay(a.case,a.run),allow_nan=False,indent=1))
