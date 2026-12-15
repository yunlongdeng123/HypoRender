"""Reduce uncorroborated colour when the logged exposure has a new silhouette."""
import sys
import io

import cv2
import numpy as np
from PIL import Image
from full_geom_donor import CAM, PILOT
from full_geom_soft import evidence, channel, motion
from full_geometry_probe import features, registration
from tri_run import HERE, MODEL, require, read, sha, immutable
from tri_observation import png, digest, NATIVE
from tri_audit import processed


def correct(target,source,mask):
    # Penalise large low-frequency residuals. A real object present in the
    # photograph but absent in both 35K renders has no stereo support.
    delta=source.astype("f")-target
    power=cv2.GaussianBlur(np.square(delta).mean(2),(0,0),3.5)
    confidence=1/(1+(power/(29.**2))**2)
    alpha=confidence*mask
    out=np.rint(target+alpha[:,:,None]*delta).astype("uint8")
    return out


def run(case,stage):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(123)
    root=HERE/("full_"+case+"_01")
    directory=root/"geometry04"/CAM
    directory.mkdir(exist_ok=True,parents=True)
    anchor=root/"geometry03"/CAM/"full.json"
    prev=read(anchor)
    require(prev["verified"] and prev["checkpoint"]==MODEL and not prev["remaining"] and
            prev["case"]==case and prev["camera"]==CAM,"Unverified transfer")
    geometry=read(root/"geometry02/full"/CAM/"metrics.json")
    conditions=read(root/"tri"/CAM/"conditions.json")
    original=read(root/"source"/case/CAM/"complete.json")
    for k in ("pilot","clip"):
        if k==stage:break
        p=read(directory/(k+".json"))
        require(p["verified"] and not p["remaining"] and p["geometry"]==sha(anchor) and p["code"]==sha(__file__),
                "Changed or incomplete pilot")
    ids=dict(pilot=PILOT,clip=range(29,46),full=range(21,96))[stage]
    out={}
    changes={}
    prior=None
    for i in ids:
        r=prev["rows"][str(i)]
        target=channel(conditions["frames"][i],i)
        old=channel(r,i)
        source=channel(original["rows"][i]["source"],i)
        path=root/"native"/case/CAM/("raw%03d"%i)
        rec=read(path/"receipt.json")
        owner=processed(png(path/"owner.png",rec["files"]["owner.png"],True,NATIVE),True)
        mask=cv2.erode((owner==0).astype("uint8"),np.ones((9,9),"uint8")).astype(bool)
        candidate=correct(target,old,mask) if r["photo_weight"]>0 else old
        if r["decision"]:
            require(np.array_equal(candidate[~mask],target[~mask]), "Owner mismatch")
        else:
            require(np.array_equal(candidate,source),"Original changed")
        rootview=directory/("raw%03d.png"%i)
        if not rootview.exists():
            data=io.BytesIO()
            Image.fromarray(candidate).save(data,format="PNG",compress_level=3)
            with rootview.open("xb") as f:f.write(data.getvalue())
        require(np.array_equal(candidate,png(rootview,sha(rootview))),"Changed image")
        current=dict(condition=target,source=source,donor=old,candidate=candidate,static=mask)
        if prior is not None and stage!="pilot":
            changes[str(i)]=motion(prior,current)
        prior=current
        t=features(target,mask)
        reg=registration(t,features(candidate,mask))
        out[str(i)]=dict(path=str(rootview),width=832,height=480,sha256=sha(rootview),
            rgb_sha256=digest(candidate.tobytes()),decision=r["decision"],photo_weight=r["photo_weight"],
            registration=reg,edge=evidence(target,candidate,mask),
            original_edge=geometry["rows"][str(i)]["mae_low"])
    pending=[int(i) for i,r in out.items() if r["edge"]["reject"]]
    stats={}
    if changes:
        for key in ("condition","source","donor","candidate"):
            a=[r[key]["mean"] for r in changes.values()]
            stats[key]=dict(peak=max(a),median=float(np.median(a)))
    matched=[r["registration"]["scale"] for r in out.values() if r["registration"]["reliable"]]
    summary=dict(stats=stats,matched=len(matched),min_scale=min(matched,default=None),
        max_scale=max(matched,default=None),remaining=pending,
        repaired=[int(k) for k,r in out.items() if r["decision"]])
    data=dict(verified=True,case=case,camera=CAM,stage=stage,checkpoint=MODEL,code=sha(__file__),
        geometry=sha(anchor),review=sha(HERE/"full_geometry_probe.py"),source=sha(root/"source"/case/CAM/"complete.json"),
        rows=out,protected_changed=0,changes=changes,visual_acceptance=None,recam=False,**summary)
    immutable(directory/(stage+".json"),data)
    print(stage,summary,flush=True)


if __name__=="__main__":
    require(sys.argv[1] in ("right10","right025") and sys.argv[2] in ("pilot","clip","full"), "Case")
    run(*sys.argv[1:])
