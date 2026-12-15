"""Read-only observation experiment in progressive/full_merge_render01 on AutoDL.

Inputs are this file plus the stdout of full_merge_render_plan.py in plan.json.
Run with drivingeditor CPU Python -Bu under taskset on two CPUs, CUDA hidden,
all BLAS and OMP thread counts 1. The two scenarios share the same rig, clock
and recorded traffic. The only retained illustration is one small montage.
"""
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"full_state02"))
import full_state as f
import full_state_cpu as cpu
from full_state import CAM,NAMES,read,require,sha,digest
from full_state_portable import rounded
from full_state_cases import footprints
from full_state_observation import Observation

BRANCHES=("blocked","yield")
FOUR=(0,20,23,43)
CLIP=tuple(range(14,31))
SAMPLES=(20,23,43,90,145)


def packet(s,r):
    req=s.request(r["raw"])
    for name,T in r["controlled"].items():
        req["actors"][name]=f.controlled(T)
    c=s.compile(req)
    require(digest(rounded(c.read()))==r["digest_6dp"],"Cross-host control, pose or clock mismatch")
    return c


def inspect(batch,commit,baseline):
    w=commit.read()
    i=w["raw"]
    require(batch["actor_boxes"]==footprints(w) and batch["deleted"]==[] and batch["timestamp_us"]==w["timestamp_us"]
            and batch["raw"]==i and batch["commit_sha256"]==commit.sha256,"State divergence")
    result=dict(world=commit.sha256)
    for camera in CAM:
        view=batch["views"][camera]
        owner=view["owner"]
        m=owner==NAMES["a3"]
        count=int(m.sum())
        require(count==view["visible_owner_px"]["a3"] and all(np.isfinite(view[k]).all()
                for k in ("rgb","depth","alpha")),"Visibility transport failure")
        base=baseline[camera][i]["control"]
        if not w["anchor_edits"]:
            require(view["digests"]==base["layers"],"Raw log did not replay")
        box=None
        touch=False
        if count:
            y,x=np.nonzero(m)
            box=list(map(int,(x.min(),y.min(),x.max(),y.max())))
            touch=bool(box[0]==0 or box[1]==0 or box[2]==479 or box[3]==319)
        result[camera]=dict(signature=digest(view["digests"]),rgb=view["digests"]["rgb"],
             a3=count,a9=view["visible_owner_px"]["a9"],base_a3=base["owners"]["a3"],box=box,edge=touch,
             shadow_changed=view["digests"]["shadow"]!=base["layers"]["shadow"],
             changed=view["digests"]["rgb"]!=base["layers"]["rgb"])
    return result


def spans(ids):
    out=[]
    for i in sorted(ids):
        if out and i==out[-1][1]+1:
            out[-1][1]=i
        else:
            out.append([i,i])
    return out


def summarize(data,ids):
    ret={}
    for name in BRANCHES:
        obj=dict(queries=3*len(ids),states=digest([data[i][name]["world"] for i in ids]),cameras={})
        for c in CAM:
            v={i:data[i][name][c] for i in ids}
            values=list(v.values())
            keep=("a3","a9","base_a3","box","edge")
            obj["cameras"][c]=dict(layer_trace_sha256=digest([r["signature"] for r in values]),
                rgb_sha256=digest([r["rgb"] for r in values]),a3_pixels=sum(r["a3"] for r in values),
                a3_visible=spans(i for i,r in v.items() if r["a3"]),
                a3_at_edge=spans(i for i,r in v.items() if r["edge"]),
                shadow_changed=sum(r["shadow_changed"] for r in values),
                rgb_changed=sum(r["changed"] for r in values),
                anchors={str(i):{k:v[i][k] for k in keep} for i in (0,14,20,23,30,33,43,70,90,145,198) if i in v})
        ret[name]=obj
    ret["differences"]={c:dict(rgb=sum(data[i]["yield"][c]["rgb"]!=data[i]["blocked"][c]["rgb"] for i in ids),
        a3_owner_count=sum(data[i]["yield"][c]["a3"]!=data[i]["blocked"][c]["a3"] for i in ids)) for c in CAM}
    return ret


def paint(board,results,i):
    # Same physical timestamp side by side. The JPEG is diagnostic only.
    y=SAMPLES.index(i)*342
    for j,name in enumerate(BRANCHES):
        x=j*811
        ImageDraw.Draw(board).text((x+6,y+3),"raw%03d    %s    front  /  front right"%(i,name),fill="white")
        for cam,off,w,h in [("front",0,480,320),("front_right",486,318,212)]:
            src=Image.fromarray(results[name]["views"][cam]["rgb"])
            if w!=480:
                src=src.resize((w,h),Image.Resampling.LANCZOS)
            board.paste(src,(x+off,y+21))


def main():
    cpu.cpu()
    require(len(os.sched_getaffinity(0))<=2,"CPU budget")
    start=time.monotonic()
    plan=read(ROOT/"plan.json")
    for name,h in plan["code"].items():
        require(sha((ROOT if name==Path(__file__).name else f.HERE)/name)==h,"Driver changed "+name)
    scene=f.Scene()
    require(plan["scene"]==scene.identity and plan["checkpoint"]==f.MODEL,"Wrong source")
    summary=read(f.HERE/"audit/summary.json")
    baseline={}
    for c in CAM:
        path=f.HERE/"audit"/(c+".json")
        require(sha(path)==summary["cameras"][c]["layer_trace_sha256"],"Changed baseline")
        baseline[c]=read(path)
    requests={}
    for name in BRANCHES:
        rows=plan["cases"][name]["rows"]
        require([r["raw"] for r in rows]==list(range(199)),"Raw clock mismatch")
        requests[name]=[packet(scene,r) for r in rows]
    require(requests["blocked"][0]==requests["yield"][0],"Branches must share a start")
    print("Bound all 398 states",round(time.monotonic()-start,2),flush=True)
    board=Image.new("RGB",(1615,342*len(SAMPLES)),(14,20,29))
    data={}
    proof=dict(schema="scene065.R15.cpu.v1",model=f.MODEL,checkpoint=f.MODEL,
        source=scene.identity,reference=plan["reference"],plan_sha256=sha(ROOT/"plan.json"),
        baseline_sha256=sha(f.HERE/"audit/summary.json"),code=plan["code"],cross_host_world_digits=6,
        comparison="Per-view 35K RGB, alpha, owner, depth and shadow digests. No image edits or new training.",
        visual_acceptance=None,recam=False,gpu_queries=0,training=0,cpu_affinity=sorted(os.sched_getaffinity(0)),
        stages={})
    with Observation(scene) as obs:
        require(summary["binding"]==obs.binding and summary["verified"],"35K backend changed")
        for stage,ids in (("four",FOUR),("clip",CLIP),("full",tuple(range(199)))):
            count=0
            for i in ids:
                if i in data:
                    continue
                results={}
                data[i]={}
                for name in BRANCHES:
                    commit=requests[name][i]
                    results[name]=obs.render(commit)
                    data[i][name]=inspect(results[name],commit,baseline)
                if i==0:
                    require(data[i]["blocked"]==data[i]["yield"],"Unequal initial observations")
                if i in SAMPLES:
                    paint(board,results,i)
                count+=1
                if len(data)%20==0:
                    print("Progress",len(data),round(time.monotonic()-start,1),flush=True)
            item=dict(raws=spans(ids),views=6*len(ids),new_views=6*count,
                      elapsed_s=round(time.monotonic()-start,3),summary=summarize(data,ids))
            proof["stages"][stage]=item
            print(stage,"verified",item["views"],"new",item["new_views"],item["elapsed_s"],flush=True)
        repeats=[]
        for name,i in (("yield",23),("blocked",20)):
            commit=requests[name][i]
            again=inspect(obs.render(commit),commit,baseline)
            require(again==data[i][name],"Cold state revisit drift")
            repeats.append(dict(branch=name,raw=i,layers=digest(again)))
    target=ROOT/"crossing.jpg"
    with target.open("xb") as dest:
        board.save(dest,"JPEG",quality=93,subsampling=0)
    proof.update(verified=True,raws=199,states=398,cameras=list(CAM),
                 unique_camera_queries=6*len(data),extra_replays=6,repeats=repeats,
                 elapsed_s=round(time.monotonic()-start,3),illustration=dict(file=target.name,
                 sha256=sha(target),raws=SAMPLES,columns="blocked then yield, front and front-right"),
                 compact_counts={name:{cam:[data[i][name][cam]["a3"] for i in range(199)] for cam in CAM}
                                 for name in BRANCHES})
    require(sum(st["new_views"] for st in proof["stages"].values())==1194,"Missing observation")
    cpu.put(ROOT/"summary.json",proof)
    print("Verified",proof["unique_camera_queries"],sha(ROOT/"summary.json"),flush=True)


if __name__=="__main__":
    main()
