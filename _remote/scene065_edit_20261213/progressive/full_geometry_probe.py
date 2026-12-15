"""Read-only CPU measurement, right10/front_right raw048..064, 832x480.

  python -Bu full_geometry_probe.py --candidate full_right10_01/geometry01/clip/front_right \
      --out full_right10_01/geometry01/tri_full_right10_zoom.json

Omit --candidate for the signed Qwen source only. Candidate filenames must
be rawNNN.png and are hashed, optionally checked against a metrics.json.
Never write any image or use candidate quality flags in scoring.
"""
import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from full_clip_audit import channel, processed
from tri_observation import MODEL, NATIVE, digest, png, read, require, sha
from tri_run import HERE

ROOT = HERE/"full_right10_01"
CASE, CAM = "right10", "front_right"
RAWS = list(range(48,65))


def rounded(x):
    return round(float(x), 5)


def stats(seq):
    a = [x for x in seq if x is not None]
    if not a:
        return dict(n=0, median=None, minimum=None, maximum=None)
    return dict(n=len(a), median=rounded(np.median(a)), minimum=rounded(min(a)), maximum=rounded(max(a)))


def landmarks(rgb, mask):
    """Scene-specific direct measurements independent of descriptor registration."""
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype("f")
    r,g,b = cv2.split(rgb.astype("f"))
    sm = cv2.GaussianBlur(gray,(5,5),1.)
    gy = cv2.Sobel(sm,cv2.CV_32F,0,1)/8
    # Wall face immediately below the shrubs. Vote over the entire strip;
    # one very sharp segment of another line cannot dominate.
    x = np.arange(136,790,3)
    slopes, levels = np.arange(.025,.086,.0025),np.arange(280,332)
    yy = np.rint(levels[None,:,None]+slopes[:,None,None]*(x[None,None,:]-416)).astype("i")
    vote = np.clip(gy[yy,x],0,5)*mask[yy,x]
    scores = vote.mean(axis=2)
    si,li = np.unravel_index(scores.argmax(),scores.shape)
    other = scores.copy()
    other[:,max(0,li-6):li+7] = 0
    fraction = float(np.mean(vote[si,li]>1.))
    reliable = bool(fraction>=.60 and scores[si,li]>1.4*other.max())
    # Subpixel crest at each sample. Contrast-normalized edge width is
    # the height of the step divided by its steepest 1-pixel increment.
    edge = yy[si,li]
    vals = gray[edge[:,None]+np.arange(-8,9),x[:,None]]
    contrast = np.median(vals[:,13:],1)-np.median(vals[:,:4],1)
    delta = np.diff(vals,axis=1)[:,3:13]
    peak = delta.max(1)
    good = (contrast>=15)&(peak>=2)&(vote[si,li]>1.)
    width = np.clip(contrast[good]/np.maximum(peak[good],1.),1.,16.)
    wall = dict(y_mid_px=int(levels[li]) if reliable else None,
                slope=rounded(slopes[si]) if reliable else None, support=rounded(fraction),
                width_px=rounded(np.median(width)) if reliable and len(width)>=60 else None,
                width_samples=int(len(width)))
    # Central red tile roof: first strip with at least 14 roof-colour pixels.
    # Report height only, because the left slope can be hidden behind a tree.
    red = (r-g>20)&(r-b>15)&(r>105)&mask
    counts = red[100:202,295:540].sum(1)
    ids = np.flatnonzero(counts>=14)
    roof_y = int(ids[0])+100 if len(ids)>=8 and ids[0]>1 and np.count_nonzero(
        counts[ids[0]:ids[0]+8]>=14)>=6 else None
    # Dark shaft silhouetted against sky. Reject a palm trunk in the same
    # field and reject invisible poles rather than treating them as x=0.
    band = sm[116:152]
    response = .5*(np.roll(band,7,1)+np.roll(band,-7,1))-band
    px = int(np.argmax(np.mean(response[:,9:121],0)))+9
    sky = float(np.mean((b-r)[116:152,px-9:px+10]))
    support = float(np.mean((response[:,px]>=12.)&mask[116:152,px]))
    pole_ok = sky>52 and support>=.68 and 10<px<120
    pole = dict(x_px=px if pole_ok else None, support=rounded(support), sky_blue_excess=rounded(sky))
    span = None if roof_y is None or not reliable else wall["y_mid_px"]-roof_y
    # Independent sharpness proxy in the fixed central roof band. Keep it
    # separate from alignment. Fine texture can include invented detail.
    small = cv2.GaussianBlur(gray,(0,0),.85)
    large = cv2.GaussianBlur(gray,(0,0),3.5)
    bandmask = mask[130:230,300:710]
    fine = (gray-small)[130:230,300:710][bandmask]
    medium = (gray-large)[130:230,300:710][bandmask]
    detail = rounded(np.linalg.norm(fine)/np.linalg.norm(medium)) if np.linalg.norm(medium)>1 else None
    return dict(wall=wall, middle_roof_top_y_px=roof_y, lamp=pole, roof_wall_span_px=span,
                roof_relative_high_frequency=detail)


def features(im,mask):
    s = cv2.SIFT_create(nfeatures=1400,contrastThreshold=.008,sigma=1.2)
    gray = cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    keys,des = s.detectAndCompute(gray[:330],mask[:330].astype("uint8")*255)
    if not keys:
        return None
    return np.array([k.pt for k in keys],"f"),np.sqrt(des/(des.sum(1,keepdims=True)+1.e-9))


def registration(a,b):
    """Fit native->tested or reference->tested, not the inverse."""
    result = dict(pairs=0,inliers=0,ratio=0.,reliable=False,scale=None,angle_deg=None,
                  shift_at_center_px=None,p90_motion_px=None)
    if a is None or b is None or min(len(a[0]),len(b[0]))<2:
        return result
    X,F = a
    Y,G = b
    bf = cv2.BFMatcher(cv2.NORM_L2)
    left, right = bf.knnMatch(F,G,k=2),bf.knnMatch(G,F,k=2)
    pairs = [(q.queryIdx,q.trainIdx) for q,z in left if q.distance<.86*z.distance
             and right[q.trainIdx][0].trainIdx==q.queryIdx]
    result["pairs"] = len(pairs)
    if len(pairs)<4:
        return result
    ii,jj = np.array(pairs).T
    p,q = X[ii],Y[jj]
    M,ok = cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=5.,
                                       maxIters=4000,confidence=.999,refineIters=20)
    if M is None or not np.isfinite(M).all():
        return result
    err = np.linalg.norm(p@M[:,:2].T+M[:,2]-q,axis=1)
    good = (ok.ravel()>0)&(err<=5.)
    p,q = p[good],q[good]
    if len(p)<2:
        return result
    sx,sy = np.ptp(p,axis=0)
    cells = len({(int(x)//139,int(y)//83) for x,y in p})
    ratio = len(p)/len(pairs)
    result.update(inliers=len(p), ratio=rounded(ratio), span_px=[rounded(sx),rounded(sy)],
                  occupied_bins=cells, fit_residual_median_px=rounded(np.median(err[good])))
    if len(p)<24 or ratio<.22 or sx<340 or sy<110 or cells<6:
        return result
    mid = np.array([415.5,239.5])
    shift = M[:,:2]@mid+M[:,2]-mid
    result.update(reliable=True,scale=rounded(np.linalg.norm(M[:,0])),
                  angle_deg=rounded(math.degrees(math.atan2(M[1,0],M[0,0]))),
                  shift_at_center_px=[rounded(x) for x in shift],
                  p90_motion_px=rounded(np.percentile(np.linalg.norm(q-p,axis=1),90)))
    return result


def anchors(item):
    return dict(pole_x=item["lamp"]["x_px"], wall_y=item["wall"]["y_mid_px"],
                roof_top_y=item["middle_roof_top_y_px"], span=item["roof_wall_span_px"])


def diff(a,b):
    return {k:None if a[k] is None or b[k] is None else a[k]-b[k] for k in a}


def summarize(rows,start,end):
    data = [rows[i] for i in range(start,end+1)]
    return dict(raw=[start,end], native_scale=stats(r["target"]["scale"] for r in data),
        target_inlier_p90_motion_px=stats(r["target"]["p90_motion_px"] for r in data),
        target_unmeasured=[i for i in range(start,end+1) if not rows[i]["target"]["reliable"]],
        reference_locked=[i for i in range(start,end+1) if rows[i]["fixed_geometry"]],
        equivalent_scale_from_full_reference=stats(r["apparent_reference_zoom"] for r in data),
        span_ratio_vs_target=stats(r["span_ratio_vs_target"] for r in data),
        absolute_landmark_error_px={k:stats(abs(r["error_px"][k]) for r in data if r["error_px"][k] is not None)
                                    for k in ("wall_y","roof_top_y","pole_x","span")},
        missing_pole=[i for i in range(start,end+1) if rows[i]["landmarks"]["lamp"]["x_px"] is None],
        wall_width_px=stats(r["landmarks"]["wall"]["width_px"] for r in data),
        roof_relative_high_frequency=stats(r["landmarks"]["roof_relative_high_frequency"] for r in data),
        changed_protected_pixels=sum(r["protected_changed"] for r in data))


def evaluate(candidate):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(123)
    native=ROOT/"native"/CASE/CAM
    src=ROOT/"source"/CASE/CAM/"clip.json"
    cp=ROOT/"tri"/CAM/"conditions.json"
    top,pack,cond=read(ROOT/"complete.json"),read(src),read(cp)
    require(top["verified"] and pack["verified"] and top["case"]==pack["case"]==cond["case"]==CASE
            and pack["camera"]==cond["camera"]==CAM and pack["stage"]=="clip"
            and top["checkpoint"]==pack["checkpoint"]==cond["checkpoint"]==MODEL
            and top["receipts"][CAM]==cond["native"] and [r["raw"] for r in pack["rows"]]==RAWS,
            "Wrong camera, case, clock or checkpoint")
    original=read(native/"complete.json",cond["native"])["rows"]
    fixed=pack["fixed"]
    require(fixed["reference_crop"]==[120,40,480,280] and fixed["reference_raw"]==70,"Reference crop")
    refpath=ROOT/"turbo/assets"/CAM/"static_reference.png"
    ref=png(refpath,fixed["fixed_reference_sha256"],False,(360,240))
    photo=png(ROOT/"reference"/(CAM+".png"),fixed["original_reference_sha256"],False,NATIVE)
    require(np.array_equal(photo[40:280,120:480],ref),"Wrong fixed crop")
    reference=processed(ref)
    ref_features=features(reference,np.ones(reference.shape[:2],bool))
    identity=dict(clip=sha(src),conditions=sha(cp),native=cond["native"],fixed=fixed)
    manifest=None
    if candidate is not None and (candidate/"metrics.json").is_file():
        mp=candidate/"metrics.json"
        manifest=read(mp)
        require(manifest["case"]==CASE and manifest["camera"]==CAM and manifest["checkpoint"]==MODEL
                and manifest["source"]==sha(src) and manifest["inputs"]==sha(cp),"Candidate metadata")
        identity["candidate_metrics"]=sha(mp)
    streams={"source":{}}
    if candidate is not None:
        streams["candidate"]={}
    native_rows={}
    for r in pack["rows"]:
        i=r["raw"]
        p=native/f"raw{i:03}"
        rec=read(p/"receipt.json",r["receipt_sha256"])
        require(rec==original[i] and rec["raw"]==i and not r["same_pose"] and r["prediction"]
                and r["quality"]["condition_rgb_sha256"]==cond["frames"][i]["rgb_sha256"],"Native binding")
        owner=png(p/"owner.png",rec["files"]["owner.png"],True,NATIVE)
        require(np.count_nonzero(owner)==r["quality"]["protected"],"Owner count")
        mask=cv2.erode((processed(owner,True)==0).astype("uint8"),np.ones((9,9),"uint8")).astype(bool)
        mask[:4]=mask[-4:]=mask[:,:4]=mask[:,-4:]=False
        target=channel(cond["frames"][i],i)
        source=channel(r["source"],i)
        images={"source":(source,r["source"]["sha256"])}
        if candidate is not None:
            path=candidate/f"raw{i:03}.png"
            sig=sha(path)
            if manifest:
                row=manifest["rows"][str(i)]
                require(sig==row["sha256"],"Candidate frame digest")
                test=png(path,sig)
                require(digest(test.tobytes())==row["rgb_sha256"],"Candidate decoded digest")
            else:
                test=png(path,sig)
            images["candidate"]=(test,sig)
        target_features=features(target,mask)
        lm=landmarks(target,mask)
        native_rows[i]=lm
        for key,(image,sig) in images.items():
            table=streams[key]
            fv=features(image,mask)
            native_fit=registration(target_features,fv)
            ref_fit=registration(ref_features,fv)
            locked=bool(ref_fit["reliable"] and ref_fit["inliers"]>=100 and ref_fit["ratio"]>=.55
                        and .85<=ref_fit["scale"]<=1.10 and abs(ref_fit["angle_deg"])<=3.)
            pt=landmarks(image,mask)
            err=diff(anchors(pt),anchors(lm))
            ratio=None if not lm["roof_wall_span_px"] or not pt["roof_wall_span_px"] else rounded(
                pt["roof_wall_span_px"]/lm["roof_wall_span_px"])
            row=dict(raw=i,sha256=sig,target=native_fit,reference=ref_fit,fixed_geometry=locked,
                     apparent_reference_zoom=rounded(ref_fit["scale"]*480/360) if locked else None,
                     landmarks=pt,error_px=err,span_ratio_vs_target=ratio,
                     protected_changed=int(np.count_nonzero((processed(owner,True)>0)&np.any(image!=source,axis=2))),
                     same_as_original_source=bool(np.array_equal(image,source)),
                     same_as_target=bool(np.array_equal(image,target)))
            if i>48:
                row.update(instant_step_px=diff(anchors(pt),anchors(table[i-1]["landmarks"])),
                           native_step_px=diff(anchors(lm),anchors(native_rows[i-1])),
                           excess_step_px=diff(err,table[i-1]["error_px"]))
            table[i]=row
        print("raw",i,[(k,v[i]["target"]["inliers"],v[i]["reference"]["inliers"]) for k,v in streams.items()],flush=True)
    summary={k:dict(early=summarize(v,48,55),late=summarize(v,56,64),
                    transition={n:v[56][n] for n in ("instant_step_px","native_step_px","excess_step_px")})
             for k,v in streams.items()}
    native_summary={}
    for key,idx in (("early",range(48,56)),("late",range(56,65))):
        native_summary[key]=dict(wall_width_px=stats(native_rows[i]["wall"]["width_px"] for i in idx),
            roof_relative_high_frequency=stats(native_rows[i]["roof_relative_high_frequency"] for i in idx))
    return dict(case=CASE,camera=CAM,raw=[48,64],frames=17,checkpoint=MODEL,source_hashes=identity,
        candidate=str(candidate) if candidate else None, code=sha(__file__), verified=True,
        native_summary=native_summary,native_landmarks=native_rows,summary=summary,streams=streams,
        measurement="RootSIFT on static rows 4..329, mutual nearest, ratio<0.86, 5 px similarity RANSAC. "
            "Fit is accepted only at >=24 inliers, >=22% ratio, >=340x110 span, >=6 spatial bins. "
            "Fixed geometry requires >=100 inliers, >=55%, apparent crop scale 0.85..1.10 and <=3 deg rotation.",
        scope="Right10 front_right Qwen composite, before ReCam. Similarity maps input grid into tested image. "
            "Reference zoom includes 480/360 crop expansion, not scale of the target viewpoint. "
            "Roof-to-wall span is a scene-specific proxy, not camera focal length. "
            "Edge width is contrast divided by peak gradient; smaller is sharper. "
            "High-frequency norm ratio can include invented detail. Null is unmeasurable. No visual pass inferred.",
        visual_acceptance=None,gpu_calls=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--candidate",type=Path)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES","")=="" and __debug__,"CPU only")
    doc=evaluate(args.candidate.resolve() if args.candidate else None)
    if args.out:
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(doc,f,ensure_ascii=False,allow_nan=False,indent=1)
            f.write("\n")
        print(sha(args.out),args.out.stat().st_size,flush=True)
    else:
        print(json.dumps(doc["summary"],allow_nan=False))
