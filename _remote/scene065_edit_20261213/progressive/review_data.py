"""Verify only approved preview media and compact, offline chart data."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from schedule import CAM, CHECKS, GROUPS, HERE, MODEL, name, schedule, sha, require, load

ROOT=CHECKS.parent

def read(path):
    return json.loads(path.read_bytes())

def put(path,obj):
    path.write_bytes((json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=1)+"\n").encode())

def verify_receipts():
    approved=read(CHECKS/"ready.json")
    require(approved["verified"] and not approved["queued"] and not approved["gpu_started"]
            and approved["checkpoint"]==MODEL,"Expected manual preflight")
    for k,h in approved["checks"].items():
        require(sha(CHECKS/(k+".json"))==h,k)
    for k,h in approved["files"].items():
        src=(HERE/k).resolve()
        if not src.is_file() and k.startswith("../ego/checks/"):
            src=CHECKS.parents[1]/"ego/checks"/src.name
        require(sha(src)==h,"Local deployment differs: "+k)
    return approved

def build():
    release=verify_receipts()
    frames=read(CHECKS/"preview.json")
    plans=load()
    expected=[name(case,raw,k) for k in range(3) for raw,cases in schedule().items() for case in cases]
    rows=frames["rows"]
    require(frames["verified"] and frames["checkpoint"]==MODEL
            and len(expected)==release["preview_images"] and [r["file"] for r in rows]==expected,"index")
    seen=set()
    nbytes=0
    index={}
    for r in rows:
        f=ROOT/"media"/r["file"]
        k=CAM.index(r["camera"])
        require(f.name==name(r["case"],r["raw"],k) and sha(f)==r["sha256"],f.name)
        with Image.open(f) as im:
            require(im.mode=="RGB" and im.size==(480,320) and im.format=="PNG",f.name)
            im.load()
        seen.add(r["sha256"])
        nbytes+=f.stat().st_size
        index[r["case"],r["raw"],k]=r
        if r["case"]=="delete_a3":
            require(r["a3_pixels"]==0,"a3 visible in ownership raster")
    for k in range(3):
        for i,cases in schedule().items():
            for case in cases[1:]:
                record=index[case,i,k]
                original=index["log",i,k]
                def image(item):
                    with Image.open(ROOT/"media"/item["file"]) as im:
                        return np.array(im)
                mask=np.any(image(record)!=image(original),axis=-1)
                require(int(mask.sum())==record["changed"],"Inconsistent pixel count")
                if case=="delete_a3":continue
                state=plans[case][i]
                if not any(state["ego_delta_map_m"]+state["a9_delta_map_m"]):
                    require(not mask.any() and record["owner_changes"]==0 and record["shadow_changes"]==0,
                            "Control failed")
    metric={}
    for i in [160,198]:
        cases=["stop_back10","stop_back05","log","stop_forward05","stop_forward10"]
        counts=[index[n,i,1]["a9_pixels"] for n in cases]
        require(all(a<b for a,b in zip(counts,counts[1:])),"Parking projection")
        require(counts[2]>index["creep05",i,1]["a9_pixels"]>index["creep10",i,1]["a9_pixels"],
                "Creep projection")
        for stage in ("05","10"):
            a,b=(index[n+stage,i,1] for n in ("creep","stop_back"))
            metric[f"raw{i}_{stage}"]=dict(a9_pixels=[a["a9_pixels"],b["a9_pixels"]],
               changed_vs_log=[a["changed"],b["changed"]],
               a3_pixels=[a["a3_pixels"],b["a3_pixels"]])
    details=dict(images=len(expected),distinct_png=len(seen),bytes=nbytes,
                 matched_order=["a9 advanced","ego stopped sooner"],paired=metric,
                 restoring_queries=frames["restores"],all_images_verified=True,
                 max_reference_mae=frames["max_mae"],ready_sha256=sha(CHECKS/"ready.json"))
    put(CHECKS/"delivery.json",details)
    groups={k:dict(cases=names,frames=raws) for k,(names,raws) in GROUPS.items()}
    groups["matched"]=dict(cases=["creep10","stop_back10","creep05","stop_back05"],frames=[160,198])
    thin={}
    for key,values in plans.items():
        fields=("raw","time_s","gap_m","ego_right_m","a9_longitudinal_delta_m","ego_longitudinal_delta_m")
        thin[key]=dict(rows=[{k:round(r[k],6) for k in fields if k in r} for r in values])
    reduced=[{k:r[k] for k in ("case","raw","camera","file","a3_pixels","a9_pixels","changed")} for r in rows]
    payload=json.dumps(dict(groups=groups,rows=reduced,plans=thin),allow_nan=False,separators=(",",":"))
    (ROOT/"data.js").write_bytes(("window.PREVIEW="+payload+";\n").encode())
    print(details)

if __name__=="__main__":
    build()
