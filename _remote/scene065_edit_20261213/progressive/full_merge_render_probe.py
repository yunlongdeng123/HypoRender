"""CPU R15 same-state owner ablation. Emits a small JSON to stdout only.

From full_merge_render01 under the full_merge_render CPU environment. No raw
outputs retained. The controlled ego, a9 and a20 remain exactly the same.
"""
from collections import Counter
from pathlib import Path
import sys
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"full_state02"))
import full_merge_render as main
from full_merge_render import f,cpu,Observation,require,read,sha,NAMES,packet
import os


def branch(scene,row,action):
    req=scene.request(row["raw"])
    for name,T in row["controlled"].items():
        if name!="a3":
            req["actors"][name]=f.controlled(T)
    if action=="delete":
        req["actors"]["a3"]=f.removed()
    return scene.compile(req)


def probes(scene,io,plan,doc):
    reverse={v:k for k,v in NAMES.items()}
    reverse[0]="static"
    output=[]
    for raw in (43,90,145):
        row=plan["cases"]["yield"]["rows"][raw]
        actual=io.render(packet(scene,row))["views"]
        restored=io.render(branch(scene,row,"restore"))["views"]
        absent=io.render(branch(scene,row,"delete"))["views"]
        for cam in ("front","front_right"):
            y,a,b=actual[cam],restored[cam],absent[cam]
            tag=NAMES["a3"]
            active=y["owner"]==tag
            require(int(active.sum())==doc["compact_counts"]["yield"][cam][raw] and
                    not np.any(b["owner"]==tag),"Check ownership")
            old=(a["owner"]==tag)&~active
            dark=old&(y["rgb"].mean(axis=2)<64)
            owners=Counter(reverse.get(int(i),"other") for i in y["owner"][dark])
            same=np.all(y["rgb"]==b["rgb"],axis=2)
            alpha=y["alpha"][active]
            output.append(dict(camera=cam,raw=raw,old=int(old.sum()),old_dark=int(dark.sum()),
                dark_owner=dict(owners),dark_equal_after_delete=int((dark&same).sum()),
                old_equal_after_delete=int((old&same).sum()),moved=int(active.sum()),
                old_static=int((old&(y["owner"]==0)).sum()),
                dark_static_unchanged=int((dark&same&(y["owner"]==0)).sum()),
                moved_low_alpha=int((alpha<.5).sum()),deleted_rgb=b["digests"]["rgb"]))
    return output


if __name__=="__main__":
    cpu.cpu()
    require(len(os.sched_getaffinity(0))<=2,"CPU budget")
    p=read(ROOT/"plan.json")
    d=read(ROOT/"summary.json")
    require(sha(ROOT/"plan.json")==d["plan_sha256"] and sha(main.__file__)==p["code"]["full_merge_render.py"],
            "Changed world")
    s=f.Scene()
    with Observation(s) as io:
        results=probes(s,io,p,d)
    print(json.dumps(dict(reference=sha(ROOT/"summary.json"),script=sha(__file__),views=27,
        scope="same yield camera and adjacent actors, only a3 changed. dark = mean RGB < 64",
        rows=results)))
