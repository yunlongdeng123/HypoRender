"""R04 supplementary static texture when no trustworthy temporal anchor is close."""
import sys
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from full_geom_soft import channel, processed, evidence, transport, motion
from full_geometry_probe import features, registration
from lateral_eval import baseline, rgb
from tri_observation import read, png, sha, require, digest, MODEL, NATIVE
from tri_run import HERE, immutable

CAM="front_right"
PILOT=[21,31,39,45]


def diffuse(target,zero,real,mask,base_mask):
    # Transport *only* exposure-aligned residuals between two native renders.
    # Raw photo RGB never determines optical flow or ownership.
    diff=real.astype("f")-zero
    new=dict(condition=target,static=mask)
    old=dict(condition=zero,static=base_mask)
    delta,conf=transport(new,old,diff,base_mask.astype("f"))
    support=cv2.distanceTransform(mask.astype("uint8"),cv2.DIST_L2,5)
    taper=np.minimum(1.,support/7.)
    density=cv2.GaussianBlur(conf,(0,0),3.)
    scale=np.clip(conf,0,1)*np.minimum(1.,density*1.4)*taper
    change=scale[:,:,None]*np.clip(delta,-68,68)
    return change,round(float((scale[mask]>.5).mean()),5)


def test(case,stage):
    require(case in ("right10","right025") and stage in ("pilot","clip","full"),"Unknown job")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(123)
    root=HERE/("full_"+case+"_01")
    base=root/"geometry03"/CAM
    base.mkdir(parents=True,exist_ok=True)
    prior=root/"geometry02/full"/CAM/"metrics.json"
    summary=read(root/"geometry02/full/summary.json")
    info=summary["cameras"][CAM]
    raw=read(prior,info["metrics_sha256"])
    repo=root/"source"/case/CAM/"complete.json"
    src=read(repo,raw["source"])
    cond=read(root/"tri"/CAM/"conditions.json",raw["inputs"])
    require(src["case"]==cond["case"]==case and src["checkpoint"]==cond["checkpoint"]==MODEL and
            src["camera"]==cond["camera"]==CAM and src["verified"],"Primary source")
    frames=PILOT if stage=="pilot" else list(range(29,46) if stage=="clip" else range(21,96))
    gate=None
    if stage!="pilot":
        rec=base/("pilot.json" if stage=="clip" else "clip.json")
        record=read(rec)
        gate=sha(rec)
        require(record["geometry"]==sha(prior) and record["verified"] and record["code"]==sha(__file__) and
                not record["remaining"] and record["protected_changed"]==0,"Not released")
    un,_,proof=baseline(CAM,0)
    rows={}
    prior_frame=None
    changes={}
    repaired=[]
    pending=[]
    for i in frames:
        item=src["rows"][i]
        r=raw["rows"][str(i)]
        require(item["raw"]==un["rows"][i]["raw"]==i and not item["same_pose"],"Exposure")
        native=root/"native"/case/CAM/("raw%03d"%i)
        rec=read(native/"receipt.json",item["receipt_sha256"])
        def layer(key,mask):
            arr=png(native/key,rec["files"][key],mask,NATIVE)
            if not mask:return processed(arr)
            return cv2.erode((processed(arr,True)==0).astype("uint8"),np.ones((9,9),"uint8")).astype(bool)
        static=layer("owner.png",True)
        before=channel(item["source"],i)
        target=channel(cond["frames"][i],i)
        fixed=channel(r,i)
        fraction=0.
        influence=0.
        if r["reject"]:
            nearby=r.get("anchors",[])
            distance=min((abs(i-j) for j in nearby),default=11)
            influence=min(1.,max(0.,(distance-3.)/7.))
            if influence>0:
                bg=layer("base_owner.png",True)
                zero=layer("base.png",False)
                orig=un["rows"][i]
                require(np.array_equal(zero,rgb(orig["condition"])),"Reference was rendered elsewhere")
                change,fraction=diffuse(target,zero,rgb(orig["source"]),static,bg)
                corrected=(1-influence)*fixed+influence*(target.astype("f")+change)
                fixed=np.clip(np.rint(corrected),0,255).astype("uint8")
                repaired.append(i)
            require(np.array_equal(fixed[~static],target[~static]),"Moved vehicle pixels")
        else:
            require(np.array_equal(fixed,before),"Unchanged frame drift")
        after=evidence(target,fixed,static)
        if after["reject"]:pending.append(i)
        edges=registration(features(target,static),features(fixed,static))
        stamp=dict(registration=edges,static_support=fraction,photo_weight=round(influence,5),
                   decision=r["reject"],edge=after)
        file=base/("raw%03d.png"%i)
        if not file.exists():
            buf=io.BytesIO()
            Image.fromarray(fixed).save(buf,"PNG",compress_level=3)
            with file.open("xb") as dest:dest.write(buf.getvalue())
        require(np.array_equal(fixed,png(file,sha(file))),"Replay mismatch")
        stamp.update(path=str(file),width=832,height=480,sha256=sha(file),rgb_sha256=digest(fixed.tobytes()))
        rows[str(i)]=stamp
        current=dict(condition=target,source=before,candidate=fixed,static=static)
        if prior_frame is not None and stage!="pilot":
            changes[str(i)]=motion(prior_frame,current)
        prior_frame=current
    data=dict(verified=True,code=sha(__file__),transport=sha(HERE/"full_geom_soft.py"),
              checkpoint=MODEL,case=case,camera=CAM,stage=stage,prior=gate,
              geometry=sha(prior),repaired=repaired,remaining=pending,protected_changed=0,baseline=proof,
              exposure="same camera and raw, only static photo residual transported on 35K flow",
              visual_acceptance=None,recam=False,rows=rows,changes=changes)
    immutable(base/(stage+".json"),data)
    print(stage,"updated",repaired,"outliers",pending,flush=True)
    print("registrations",[(i,x["static_support"],x["registration"]["scale"],x["registration"]["inliers"])
                           for i,x in rows.items() if int(i) in PILOT],flush=True)
    for key in ("source","candidate","condition"):
        values=[x[key]["mean"] for x in changes.values()]
        if values:print(key,len(values),float(np.median(values)),max(values),flush=True)


if __name__=="__main__":
    test(*sys.argv[1:])
