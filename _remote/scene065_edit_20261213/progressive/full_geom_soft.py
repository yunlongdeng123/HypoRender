"""Protect target-view geometry from incorrect fixed-reference zoom, offline R04.

Input files are read-only. Only static-view appearance residuals travel between
frames. Do not use these future-looking results for causal control.
"""
import argparse
import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from full_clip_audit import channel, motion, processed
from tri_observation import read, png, sha, require, digest, MODEL, NATIVE
from tri_run import HERE, CAM, immutable


def evidence(target, candidate, valid):
    def edges(x):
        y=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
        return cv2.Canny(cv2.GaussianBlur(y,(5,5),1.),22,50)>0
    def support(m,g):
        d=cv2.distanceTransform((~g).astype("uint8"),cv2.DIST_L2,3)
        return float(np.mean(d[m]<=4.)) if m.any() else None
    a,b=edges(target),edges(candidate)
    w=valid.copy()
    w[320:]=False
    q,p=a&w,b&w
    err=float(np.abs(cv2.blur(target,(15,15)).astype("f")-cv2.blur(candidate,(15,15)))[w].mean())
    target_share,source_share=support(q,b),support(p,a)
    enough=min(int(q.sum()),int(p.sum()))>1200 and w.sum()>60000
    reject=bool(enough and err>22 and source_share<.58 and target_share<.80)
    return dict(reject=reject,mae_low=err,target_edge_match=target_share,source_edge_match=source_share,
                native_edges=int(q.sum()),generated_edges=int(p.sum()),supported=bool(enough))


def transport(dest,donor,residual,confidence):
    # Only motion of the target 35K sequence is allowed to establish matches.
    def gray(a):
        return cv2.cvtColor(a["condition"],cv2.COLOR_RGB2GRAY)
    def flow(a,b):
        return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a,b,None)
    first,second=gray(dest),gray(donor)
    f,g=flow(first,second),flow(second,first)
    coords=np.indices(first.shape,dtype="f")[::-1].transpose(1,2,0)+f
    def warp(x):
        return cv2.remap(x,coords,None,cv2.INTER_LINEAR)
    fb=np.linalg.norm(f+warp(g),axis=2)
    luma=np.abs(first.astype("f")-warp(second))
    trusted=np.exp(-.5*(np.minimum(8.,fb/2.5)**2+np.minimum(8.,luma/22.)**2))*dest["static"]
    score=warp(confidence)*trusted
    # Gaps cannot spread texture into an occlusion on the following step.
    numerator=warp(residual*confidence[:,:,None])
    denom=warp(confidence)
    correction=numerator/np.maximum(.01,denom)[:,:,None]
    return correction,score


def render(root, case, cam, stage, folder):
    cv2.setNumThreads(1)
    dates=range(48,65) if stage=="clip" else range(21,96)
    prefix="clip" if stage=="clip" else "complete"
    ledger=root/"source"/case/cam/(prefix+".json")
    doc=read(ledger)
    require(doc["verified"] and doc["checkpoint"]==MODEL and doc["camera"]==cam and doc["case"]==case
            and doc["stage"]==stage, "Source binding")
    cond=read(root/"tri"/cam/"conditions.json")
    folder.mkdir(exist_ok=True,parents=True)
    data,records={},{}
    for r in doc["rows"]:
        i=r["raw"]
        if i not in dates:continue
        require(not r["same_pose"] and r["quality"]["protected_changed"]==0, "Wrong trial")
        src=channel(r["source"],i)
        image=channel(cond["frames"][i],i)
        p=root/"native"/case/cam/("raw%03d"%i)
        rec=read(p/"receipt.json",r["receipt_sha256"])
        mask=processed(png(p/"owner.png",rec["files"]["owner.png"],True,NATIVE),True)==0
        static=cv2.erode(mask.astype("uint8"),np.ones((9,9),"uint8")).astype(bool)
        records[i]=evidence(image,src,static)
        data[i]=dict(source=src,condition=image,static=static)
    require(list(data)==list(dates), "Timeline")
    # Sweep both ways. All valid frames remain byte-for-byte unchanged.
    radius=10
    for order in (list(dates),list(reversed(dates))):
        last=None
        for i in order:
            v=data[i]
            if not records[i]["reject"]:
                last=i
                delta=v["source"].astype("f")-v["condition"]
                confidence=v["static"].astype("f")
            elif last is not None and abs(last-i)<=radius:
                donor=i+int(np.sign(last-i))
                delta,confidence=transport(v,data[donor],delta,confidence)
                weight=confidence/(1.+abs(last-i))
                records[i].setdefault("anchors",[]).append(last)
                v["sum"]=v.get("sum",0)+delta*weight[:,:,None]
                v["den"]=v.get("den",0)+weight
    scores={}
    prev=None
    for i in dates:
        v,r=data[i],records[i]
        corrected=v["source"]
        if r["reject"]:
            den=v.pop("den",np.zeros(v["static"].shape,"f"))
            total=v.pop("sum",np.zeros(v["source"].shape,"f"))
            def blur(a,s):
                return cv2.GaussianBlur(a,(0,0),s)
            # Use normalized convolution on transported appearance only.
            # Broad low-frequency corrections fade across unreliable regions.
            wide=blur(den,9.)
            low=blur(total,9.)/np.maximum(.04,wide)[:,:,None]
            avg=total/np.maximum(.02,den)[:,:,None]
            support=cv2.distanceTransform(v["static"].astype("uint8"),cv2.DIST_L2,5)
            blend=np.minimum(1.,support/9.)
            high=np.minimum(1.,den*8)*np.minimum(1.,blur(den,3.)*6)
            add=(np.clip(low,-24.,24.)[:,:, :]+np.clip(avg-low,-48.,48.)*high[:,:,None])*blend[:,:,None]
            corrected=np.clip(np.rint(v["condition"].astype("f")+add),0,255).astype("uint8")
            # The 35K condition is the fallback at low-confidence pixels.
            # No generated contents from a rejected view survive the decision.
            require(np.array_equal(corrected[~v["static"]],v["condition"][~v["static"]]),"Dynamic leak")
            r.update(transfer_pixels=int((np.abs(add)>.5).any(2).sum()),static_pixels=int(v["static"].sum()))
        r["after"]=evidence(v["condition"],corrected,v["static"])
        v["candidate"]=corrected
        path=folder/("raw%03d.png"%i)
        buffer=io.BytesIO()
        Image.fromarray(corrected).save(buffer,"PNG",compress_level=3)
        b=buffer.getvalue()
        if not path.exists():
            tmp=path.with_suffix(".%d.tmp"%os.getpid())
            tmp.write_bytes(b)
            os.link(tmp,path)
            tmp.unlink()
        require(sha(path)==digest(b),"Changed candidate")
        r.update(path=str(path),sha256=sha(path),rgb_sha256=digest(corrected.tobytes()),
                 width=832,height=480)
        if prev is not None:scores[i]=motion(prev,v)
        prev=v
    stats={}
    for key in ("source","candidate","condition"):
        seq=[v[key]["mean"] for v in scores.values()]
        stats[key]=dict(median_mae=float(np.median(seq)),peak_mae=max(seq),peak_raw=int(np.argmax(seq))+dates.start+1)
    report=dict(case=case,camera=cam,stage=stage,source=sha(ledger),checkpoint=MODEL,
        code=sha(__file__),motion_code=sha(HERE/"full_clip_audit.py"),inputs=sha(root/"tri"/cam/"conditions.json"),
        rejected=[i for i,r in records.items() if r["reject"]],
        after=[i for i,r in records.items() if r["after"]["reject"]],rows={str(i):r for i,r in records.items()},
        summary=stats,pairs={str(i):r for i,r in scores.items()},verified=True,visual_acceptance=None,
        production=False,scope="offline camera-source probe, signed originals unmodified")
    immutable(folder/"metrics.json",report)
    print(stage,cam,report["rejected"],report["after"],stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=("right10","right025"))
    parser.add_argument("cam",choices=CAM)
    parser.add_argument("stage",choices=("clip","full"))
    p=parser.parse_args()
    root=HERE/("full_"+p.case+"_01")
    render(root,p.case,p.cam,p.stage,root/"geometry02"/p.stage/p.cam)
