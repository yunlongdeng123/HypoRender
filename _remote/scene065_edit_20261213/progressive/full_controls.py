"""Paired R20 and R22 checks. Read only native frames, recorded releases and physical calibration."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from tri_observation import Scene,proof,read,require,sha,CAM,COUNT,png,NATIVE,MODEL,digest
from tri_run import HERE,immutable

def stream(case,cam):
    root=HERE/"gpu_runs"/(case+("_full02" if case=="stop_back10" else "_full01"))
    scene=Scene(case)
    st=read(root/"tri"/cam/"stream.json")
    require(st["verified"] and st["frames"]==COUNT and st["checkpoint"]==MODEL,"Stream")
    d=root/"native"/case/cam
    native=read(d/"complete.json",st["native_sha256"])["rows"]
    out=read(root/"outputs"/case/(cam+".json"),st["joined_sha256"])["rows"]
    align=root/"tri/align04"
    report=read(align/"audit.json")
    require(report["accepted"] and report["streams"][cam]==sha(root/"tri"/cam/"stream.json"),"Aligned release")
    fixed=read(align/cam/"frames.json",report["aligned"][cam])["rows"]
    for i in range(COUNT):
        r=native[i]
        scene.calibration(i,cam,r)
        require(r["raw"]==i==out[i]["raw"]==fixed[i]["raw"],"Timestamp")
        y=png(d/f"raw{i:03d}"/"native.png",r["files"]["native.png"],size=NATIVE)
        require(r["rgb"]==digest(y.tobytes()),"Original pixels")
        if i==160:
            yield i,y,r
        if case.startswith("creep"):
            rgb=[png(x[i]["path"],x[i]["sha256"]) for x in [out,fixed]]
            yield i,[y,*rgb],r

def compare(cam):
    inputs=[]
    meta={}
    for c in ("creep05","creep10","stop_back05","stop_back10"):
        rows=[]
        for i,image,r in stream(c,cam):
            if isinstance(image,np.ndarray):
                meta[c]=dict(raw=i,gap_m=Scene(c).plan[i]["gap_m"],pixels_changed=r["changed"],
                    native=r["rgb"],base=r["base"],camera_sha256=proof(r["camera"]))
            else:
                rows.append([digest(x.tobytes()) for x in image])
        if c.startswith("creep"):inputs.append(rows)
    require(all(len(x)==COUNT for x in inputs),"Missing pair")
    diff=np.array(inputs[0])!=np.array(inputs[1])
    changed={}
    for j,k in enumerate(["native","recam_raw","recam_aligned"]):
        ids=np.nonzero(diff[:,j])[0].tolist()
        changed[k]=dict(first=ids[0] if ids else None,count=len(ids),
                         early=sum(i<=130 for i in ids),pre_action_hash=[proof([r[j] for r in rows[:131]]) for rows in inputs])
    for v in ["05","10"]:
        a,b=meta["creep"+v],meta["stop_back"+v]
        require(round(a["gap_m"],3)==round(b["gap_m"],3) and
                a["camera_sha256"]!=b["camera_sha256"] and a["base"]==b["base"],"Unpaired camera")
        if cam=="front_right":require(a["native"]==a["base"]!=b["native"],"Right control")
    return meta,changed

if __name__=="__main__":
    gaps,early={},{}
    for cam in CAM:
        gaps[cam],early[cam]=compare(cam)
        print(cam,{k:(v["first"],v["early"]) for k,v in early[cam].items()},flush=True)
    first=min(r["native"]["first"] for r in early.values() if r["native"]["first"] is not None)
    require(first==131,"Native future leak")
    report=dict(checkpoint=MODEL,views=list(CAM),frames=COUNT,R20=gaps,R22=early,
                raw_generator_allowed=False,closed_loop_policy_tested=False,code_sha256=sha(__file__),
                source=["creep05_full01","creep10_full01","stop_back05_full01","stop_back10_full02"])
    immutable(HERE/"logs/full_controls01.json",report)
