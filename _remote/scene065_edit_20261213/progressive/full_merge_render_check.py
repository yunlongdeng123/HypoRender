"""Validate the portable R15 summary independently on the local workspace.

python -B full_merge_render_check.py [--fetch]
Rebuild the exact 398-state CPU plan and compare the reported per-camera owner
counts across all stages. --fetch reads two explicitly named, size-limited files
via ssh and checks both digests before saving. Media remains on D:.
"""
import argparse
from itertools import product
from io import BytesIO
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image

import full_state as f
from full_merge_render_plan import plan
from schedule import CHECKS,require,sha,MODEL,CAM

FOLDER=CHECKS.parent/"gpu"
JSON=FOLDER/"checks/tri_full_merge_render.json"
IMAGE=FOLDER/"media/merge/crossing.jpg"
REMOTE="/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive/full_merge_render01"


def ssh(cmd):
    return subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10","wm-vgpu-1011",
        "cd "+REMOTE+" && "+cmd],check=True,stdout=subprocess.PIPE,timeout=45).stdout


def remote(name,limit):
    require(name in ("summary.json","crossing.jpg"),"Unexpected artifact")
    size=int(ssh("stat -c %s "+name))
    require(0<size<=limit,"Unexpected transfer size")
    content=ssh("head -c "+str(size)+" "+name)
    require(len(content)==size and f.digest(content)==ssh("sha256sum "+name).decode().split()[0],"Transfer mismatch")
    return content


def save(path,content):
    if path.exists():
        require(path.read_bytes()==content,"Existing evidence changed")
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as fp:fp.write(content)


def physical_comparison(recipe,doc):
    """Compare front-view owner movement and projected 3-D boxes independently.

    A projected cuboid bounds more than the visible surface. Its centre is a
    diagnostic and never a target for moving pixels or changing visibility.
    """
    scene=f.Scene()
    check=doc["stages"]["full"]["summary"]
    for i in (0,14,20,23,30,33,43,70):
        centres=[]
        for key in ("blocked","yield"):
            req=scene.request(i)
            for a,T in recipe["cases"][key]["rows"][i]["controlled"].items():
                req["actors"][a]=f.controlled(T)
            w=scene.compile(req).read()
            view=w["views"]["front"]
            body=w["actors"]["a3"]
            corners=np.asarray(list(product((-.5,.5),repeat=3)))*body["dims"]
            T=np.linalg.solve(view["T_map_camera"],body["pose"])
            proj=(corners@T[:3,:3].T+T[:3,3])@np.asarray(view["K"]).T
            require((proj[:,2]>0).all(),"Target straddles the near plane")
            x=proj[:,0]/proj[:,2]
            lo,hi=x.min(),x.max()
            record=check[key]["cameras"]["front"]["anchors"][str(i)]
            box=record["box"]
            require(box is not None and min(hi,box[2])>max(lo,box[0]),"Owner outside projection")
            centres.append([(lo+hi)/2,(box[0]+box[2])/2])
        motion=np.subtract(*centres)
        if i==0:
            require((motion==0).all(),"Unequal initial frame")
        else:
            require((motion>0).all(),"Merge did not move a3 to the left")
        print("raw%03d   leftward shift  3D %.2f px   owner %.2f px"%(i,*motion))


def verify(doc,photo):
    require(doc["schema"]=="scene065.R15.cpu.v1" and doc["verified"] and doc["checkpoint"]==MODEL
            and tuple(doc["cameras"])==CAM and not doc["recam"] and doc["gpu_queries"]==0
            and doc["states"]==398 and doc["unique_camera_queries"]==1194 and doc["extra_replays"]==6
            and len(doc["cpu_affinity"])<=2 and doc["visual_acceptance"] is None,"Invalid scope")
    require(doc["reference"]==sha(FOLDER/"checks/tri_full_actors.json") and
            doc["baseline_sha256"]==sha(FOLDER/"checks/tri_full_state_cpu.json"),"Evidence binding")
    recipe=plan()
    require(doc["plan_sha256"]==f.digest(recipe) and doc["code"]==recipe["code"] and doc["source"]==recipe["scene"],
            "Control or renderer drift")
    require([(r["branch"],r["raw"]) for r in doc["repeats"]]==[("yield",23),("blocked",20)],
            "Missed revisits")
    require(f.digest(photo)==doc["illustration"]["sha256"] and doc["illustration"]["raws"]==[20,23,43,90,145],
            "Montage binding")
    with Image.open(BytesIO(photo)) as im:
        im.load()
        require(im.format=="JPEG" and im.size==(1615,1710),"Montage dimensions")
    stages={"four":(0,20,23,43),"clip":tuple(range(14,31)),"full":tuple(range(199))}
    seen=set()
    for key,ids in stages.items():
        block=doc["stages"][key]
        require(block["views"]==len(ids)*6 and block["new_views"]==len(set(ids)-seen)*6
                and [i for low,high in block["raws"] for i in range(low,high+1)]==list(ids),"Stage overlap")
        seen.update(ids)
        stage=block["summary"]
        for c in CAM:
            for branch in ("yield","blocked"):
                values=doc["compact_counts"][branch][c]
                require(len(values)==199 and all(type(v) is int and 0<=v<=480*320 for v in values),
                        "Invalid owner count")
                stats=stage[branch]["cameras"][c]
                require(stats["a3_pixels"]==sum(values[i] for i in ids) and
                    [i for low,high in stats["a3_visible"] for i in range(low,high+1)]==[i for i in ids if values[i]],
                    "Owner visibility mismatch")
                for raw,row in stats["anchors"].items():
                    require(row["a3"]==values[int(raw)] and
                            row==doc["stages"]["full"]["summary"][branch]["cameras"][c]["anchors"][raw],
                            "Inconsistent stage anchor")
            counts=doc["compact_counts"]
            require(counts["yield"][c][0]==counts["blocked"][c][0] and
                stage["differences"][c]["a3_owner_count"]==sum(counts["yield"][c][i]!=counts["blocked"][c][i]
                                                              for i in ids),"Wrong paired counts")
    for name in ("yield","blocked"):
        vals=doc["compact_counts"][name]
        require(all(vals["front"][i]>0 for i in range(14,34)),"Crossing identity lost")
        ss=doc["stages"]["full"]["summary"][name]["cameras"]
        print(name,{cam:(ss[cam]["a3_visible"],ss[cam]["a3_at_edge"]) for cam in CAM})
    physical_comparison(recipe,doc)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    args=parser.parse_args()
    summary=remote("summary.json",250000) if args.fetch else JSON.read_bytes()
    photo=remote("crossing.jpg",1500000) if args.fetch else IMAGE.read_bytes()
    verify(json.loads(summary),photo)
    if args.fetch:
        require(IMAGE.resolve().drive.lower()=="d:","Use the designated media volume")
        save(IMAGE,photo)
        save(JSON,summary)
    print("Verified",len(summary),sha(JSON),len(photo),sha(IMAGE))
