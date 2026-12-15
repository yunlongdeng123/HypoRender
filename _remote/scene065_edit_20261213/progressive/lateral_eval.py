"""Paired 35K versus actual exposure source evaluation. Leave original streams untouched."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import cv2

import lateral_quality as motion
from tri_audit import processed
from tri_observation import read, sha, png, Scene, require, MODEL, CAM, NATIVE
from tri_cost import KEEP
from schedule import HERE
from tri_audit_vision import half, lag_score

cv2.setNumThreads(1)
VIEWS=("right025","right05","left05")


def rgb(row):
    image=png(row["path"],row["sha256"])
    require(hashlib.sha256(image.tobytes()).hexdigest()==row["rgb_sha256"],"Pixel drift")
    return image


def mae(x,y,mask=None):
    delta=np.abs(x.astype(np.int16)-y)
    return round(float((delta if mask is None else delta[mask]).mean()),4)


def median(values):
    ok=[v for v in values if v is not None]
    return round(float(np.median(ok)),4) if ok else None


def actor(x,ref,mask):
    r,g,b=x[mask].astype(float).T
    return dict(n=len(r),mae=mae(x,ref,mask),cyan=round(float(100*np.mean((g-r>40)&(b-r>40))),3),
        rgb=[round(float(k.mean()),2) for k in (r,g,b)])


def baseline(cam,start):
    k="CAM_"+cam.upper()
    p=KEEP/f"pairs/keep/{k}/w{start:03d}_{start+120:03d}.json"
    r=KEEP/f"runs/keep/{k}/w{start:03d}_{start+120:03d}_steps50/complete.json"
    b=read(r)
    pair=read(p,b["identity"]["pair_sha256"])
    require(pair["checkpoint_sha256"]==MODEL and pair["camera"]==k and b["identity"]["seed"]==0
          and b["finite_model_outputs"]==50 and pair["raw_start"]==start,"Baseline")
    return pair,b,sha(r)


def compare(top,case,cam,route,starts):
    require(case in VIEWS and cam in CAM,"Unsupported view")
    root=HERE/"gpu_runs"/(case+"_full01")
    orig=root/"tri"/cam
    index=read(orig/"stream.json")
    board=Scene(case)
    previous=None
    rawdata=[]
    changes={}
    exported=[]
    quarter=lambda x:half(half(x))
    src,dst=[],[]
    for start in starts:
        base,ref,ref_sha=baseline(cam,start)
        w,=[w for w in index["windows"] if w["start"]==start]
        old=read(w["receipt"],w["receipt_sha256"])
        native=read(w["pair"],w["pair_sha256"])
        new=top/case/cam/str(start)
        if route in ("actual","surface","dynamic"):
            d=read(new/"formal/complete.json")
            pair=read(new/"pair.json",d["identity"]["pair_sha256"])
            require(pair["edited_pair_sha256"]==w["pair_sha256"] and pair["keep_complete_sha256"]==ref_sha
                and pair["case"]==case and pair["camera"]==cam and not pair["source_is_condition"]
                and d["identity"]["steps"]==d["finite_model_outputs"]==50 and d["identity"]["seed"]==0
                and d["phase"]=="formal" and d["performance"]["vae_hits"]==0
                and d["identity"]["offset_m"]==0 and len(d["frames"])==121,"Unverified treatment")
            if route=="dynamic":
                validation=read(new/"formal/pose.json")
                require(validation["verified"] and len(validation["effective_poses"])==50 and
                    validation["effective_poses"]==[validation["key"]]*50 and
                    validation["sha256"]==sha(new/"formal/complete.json") and
                    pair["scalar_replaced_at_model_input"] and
                    pair["control_pair_sha256"]==sha(HERE/"lateral_actual01"/case/cam/str(start)/"pair.json"),
                    "Missing dynamic camera evidence")
            if route=="surface":
                from lateral_pairs import surface_pair
                proof=surface_pair(top/case/cam,start,files=True)
                require(pair==dict(proof,code=d["identity"]["code"]) and
                        pair["surface_sha256"]==sha(HERE/"lateral_surface01"/case/cam/"complete.json"),
                        "Repaired input provenance changed")
        else:
            pair,d=native,old
        changes[start]=dict(keep=ref_sha,parent=w["receipt_sha256"],cuda_s=d["real_cuda_sampling_seconds"],
            trial=sha(new/"formal/complete.json") if route!="original" else w["receipt_sha256"])
        for j in range(121):
            i=start+j
            if start!=(0 if i<99 else 78):
                continue
            q=pair["rows"][j]
            un=base["rows"][j]
            r=d["frames"][j]
            require(q["raw"]==un["raw"]==i and r["key"]==f"raw{i:03d}" and
                r["step"]==j and (route=="surface" or q["condition"]==native["rows"][j]["condition"]) and
                q["source"]==(un["source"] if route!="original" else q["condition"]),"Pair or time drift")
            exported.append((Path(r["path"]),r["sha256"]))
            n0,n1,actual,y0,y=map(rgb,(un["condition"],q["condition"],un["source"],ref["frames"][j],r))
            physical=rgb(native["rows"][j]["condition"]) if route=="surface" else n1
            changes_rgb=not np.array_equal(n0,physical)
            require(changes_rgb==(20<i<96),"Unexpected lateral support")
            row=dict(raw=i,shifted=changes_rgb,mae_keep=mae(y0,y),mae_condition=mae(y,n1))
            if previous is not None:
                row["temporal_mae"]=mae(previous,y)
            previous=y
            if changes_rgb and (i%3==0 or 53<=i<=64):
                result=motion.evaluate(n0,physical,y0,y,cam,i)
                if not 52<=i<=66:result.pop("pole",None)
                row["motion"]=result
            if not changes_rgb:
                row.update(mae_actual=mae(y,actual),keep_mae_actual=mae(y0,actual))
                if cam=="front_left" and 128<=i<=160:
                    path=root/f"native/{case}/{cam}/raw{i:03d}"
                    item=read(path/"receipt.json")
                    owner=processed(png(path/"owner.png",item["files"]["owner.png"],True,NATIVE),True)
                    row["actors"]={}
                    for name in ("a10","a1"):
                        mask=owner==board.owner_ids[name]
                        if mask.sum()<80:continue
                        row["actors"][name]={k:actor(x,actual,mask) for k,x in
                            [("actual",actual),("native",n1),("keep",y0),("edited",y)]}
            src.append(quarter(n1))
            dst.append(quarter(y))
            rawdata.append(row)
    for j,row in enumerate(rawdata):
        t=lag_score(src,dst[j],j)
        if t and t["mismatch"]:row["lag"]=t
    tracked=[r["motion"] for r in rawdata if r.get("motion",{}).get("reliable")]
    returned=[r for r in rawdata if r["raw"]>=96]
    def summarize(items,key):
        return median(r.get(key) for r in items)
    metrics=dict(sampled=sum("motion" in r for r in rawdata),supported=len(tracked),
        displacement_ratio=summarize(tracked,"retention"),median_epe=summarize(tracked,"epe_px"),
        returned_mae_original=summarize(returned,"mae_keep"),returned_mae_actual=summarize(returned,"mae_actual"),
        reference_mae_actual=summarize(returned,"keep_mae_actual"),suspect=[r["raw"] for r in rawdata if "lag" in r],
        temporal=summarize(rawdata,"temporal_mae"))
    return dict(case=case,camera=cam,route=route,checkpoint=MODEL,windows=changes,
        raw=[rawdata[0]["raw"],rawdata[-1]["raw"]],count=len(rawdata),stats=metrics,rows=rawdata,
        code=sha(__file__),motion_code=sha(motion.__file__),cross_view_checked=False),exported


def save(path,doc):
    data=(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        require(json.loads(path.read_bytes())==json.loads(data),"Conflict "+str(path))
    else:
        tmp=path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)


def run(top,case,cam,route,mode):
    starts={"full":[0,78],"first":[0],"second":[78]}[mode]
    assessment,files=compare(top,case,cam,route,starts)
    base=top/case/cam/"evaluation"
    if mode=="full" and route!="original":
        from gpu_review import CLIPS
        codec=CLIPS["recam"]
        name=case+"_"+cam+"_"+route
        dest=base/"media"
        dest.mkdir(parents=True,exist_ok=True)
        video=codec.encode(codec.ffmpeg_path(),dest,name,[name],{name:files})
        video.update(case=case,camera=cam,method="recam",source="actual",stream_sha256=sha(top/case/cam/"stream.json"))
        assessment["video"]=video
    save(base/(route+"_"+mode+".json"),assessment)
    print(case,cam,route,mode,assessment["stats"],flush=True)
    for r in assessment["rows"]:
        if r["raw"]==58:print("pole",r["motion"].get("pole"),flush=True)
        if r["raw"]==145:print("cars",r.get("actors"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("top",type=Path)
    p.add_argument("case",choices=VIEWS)
    p.add_argument("cam",choices=CAM)
    p.add_argument("route",choices=["original","actual","surface","dynamic"])
    p.add_argument("mode",choices=["first","second","full"])
    args=p.parse_args()
    run(args.top.resolve(),args.case,args.cam,args.route,args.mode)
