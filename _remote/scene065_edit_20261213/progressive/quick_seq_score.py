"""CPU-only left-camera 17-exposure diagnostics for the matched ReCam crops.

The camera displacement denominator always comes from unmodified 35K renders.
The true shifted RGB is unknown. Compare high-frequency content to the actual
photo as a proxy, not as a pixel-registered target. Use the same bidirectionally
checked 35K motion field for every shifted method, including failed treatments.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from types import FunctionType

if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key]="1"

import cv2
import numpy as np
import lateral_assess as shaft
import lateral_eval as ev
import lateral_quick as q
from tri_observation import MODEL, digest, png, sha, read, require


IDS = tuple(range(48,65))
ROLES = ("actual","native","warp","qwen")
ALL = ("reference",)+ROLES
BOX = (0,112,512,160)
CROP = np.s_[112:272,:512]
GRID = np.stack(np.meshgrid(np.arange(512),np.arange(160)),axis=2).astype("f")
Y = np.arange(116,268)
rnd = shaft.rnd
med = ev.median
cv2.setNumThreads(1)


def cropped(fn):
    # Copy the detector's namespace so ROI bounds are local to this test.
    return FunctionType(fn.__code__,dict(fn.__globals__,Y=Y,Y0=int(Y[0]),Y1=int(Y[-1]+1)),
                        fn.__name__,fn.__defaults__)


detect = cropped(shaft.tracks)
shape = cropped(shaft.morphology)


def pole(i,images):
    """Compare the same horizontal lines as quick_patch_measure, in sensor coordinates."""
    x = shaft.ROI[i]
    def track(a):
        canvas = np.zeros((272,512,3),np.uint8)
        canvas[CROP] = a
        return detect(canvas,x)
    tracks = {k:track(a) for k,a in images.items()}
    photo,pw = tracks["photo"]
    target,tw = tracks["target"]
    nominal = target-tracks["original"][0]
    valid = np.isfinite(photo+nominal)&(abs(nominal)>4)
    u = np.arange(512)
    def bright(rgb):
        r,g,b = rgb[Y-112].astype(float).transpose(2,0,1)
        return .9*r+.3*g-.2*b>=145
    old = ((abs(u-photo[:,None])<.35*pw[:,None])&(abs(u-target[:,None])>.60*tw[:,None]+2)
           &bright(images["photo"])&~bright(images["target"]))
    metrics = {}
    for k,pair in tracks.items():
        pos,w = pair
        s = shape(pair)
        ok = valid & np.isfinite(pos)
        def middle(value):
            return rnd(np.median(value[ok])) if ok.any() else None
        dx = pos-photo
        s.update(rows=int(ok.sum()),dx=middle(dx),nominal=middle(nominal),
                 retained=middle(np.divide(dx,nominal,out=np.zeros_like(dx),where=valid)),
                 axis_residual_px=middle(pos-target),target_error_px=middle(abs(pos-target)),
                 target_width_px=middle(tw),old_site_pixels=int(old.sum()),
                 old_site_bright=rnd(bright(images[k])[old].mean()) if old.any() else None)
        metrics[k]=s
    return metrics


def gray(image):
    return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)


def motion(native0,native1,before,after):
    # The full-frame detector in lateral_quality assumes fixed 416x240
    # half-resolution boundaries. Constrain all source patches to this crop.
    a,b,u,v = [cv2.pyrDown(gray(image)) for image in (native0,native1,before,after)]
    h,w = a.shape
    pts = cv2.goodFeaturesToTrack(a,280,.003,7,blockSize=5)
    by_cell, counts = defaultdict(list),defaultdict(int)
    native_n = 0
    for p in np.rint(pts[:,0]).astype(int) if pts is not None else []:
        x,y = p
        cell = x//32,y//24
        if not (6<=x<w-6 and 6<=y<h-6) or counts[cell]>=2:
            continue
        counts[cell]+=1
        end = ev.motion._track(a,b,p)
        if end is None:
            continue
        d = (end-p)*2
        dist = np.linalg.norm(d)
        if dist<2.5 or abs(d[0])<abs(d[1]):
            continue
        native_n+=1
        ref = ev.motion._track(a,u,p,reach=(6,6))
        if ref is None:
            continue
        ref=np.rint(ref).astype(int)
        if not (6<=ref[0]<w-6 and 6<=ref[1]<h-6):
            continue
        found = ev.motion._track(u,v,ref)
        if found is not None:
            delta = (found-ref)*2
            by_cell[cell].append((delta@d/(d@d),np.linalg.norm(delta-d),dist))
    n = sum(map(len,by_cell.values()))
    result = dict(native_n=native_n,n=n,cells=len(by_cell),reliable=False,
                  retention=None,iqr=None,epe_px=None,native_px=None)
    if n:
        ratios,err,dist = np.array([np.median(a,axis=0) for a in by_cell.values()]).T
        low,mid,high = np.percentile(ratios,[25,50,75])
        result.update(retention=rnd(mid),iqr=rnd(high-low),epe_px=rnd(np.median(err)),
                      native_px=rnd(np.median(dist)),reliable=bool(n>=8 and len(by_cell)>=6
                      and n>=.25*native_n and high-low<=.5))
    return result


def remap(img,xy):
    return cv2.remap(img,xy,None,cv2.INTER_LINEAR)


def align(prev,now):
    """Estimate static, visible support from the native path, independent of model output."""
    def optical(a,b):
        return cv2.calcOpticalFlowFarneback(gray(a),gray(b),None,.5,4,23,4,7,1.5,0)
    bwd,fwd = optical(now,prev),optical(prev,now)
    xy = GRID+bwd
    ok = np.linalg.norm(bwd+remap(fwd,xy),axis=2)<1.5
    ok &= np.all((xy>=2)&(xy<np.array([510,158])),axis=2)
    ok &= abs(remap(prev,xy).astype("f")-now).mean(2)<8
    return xy,ok


def detail(rgb):
    g = gray(rgb).astype("f")
    return float(abs(g-cv2.GaussianBlur(g,(0,0),1.5)).mean())


def row_metrics(i,imgs,previous):
    ref,src,target = imgs["photo"],imgs["original"],imgs["target"]
    high = detail(ref)
    require(high>0, "Empty photo")
    tracks = pole(i,imgs) if i in shaft.ROI else {}
    row = dict(raw=i,photo_sharpness=rnd(high),native_input_detail_error=rnd(abs(high-detail(target))))
    flows = {k:align(previous[k],imgs[k]) for k in ("original","target")} if previous else {}
    for k in ALL:
        im = imgs[k]
        sharp = detail(im)
        corr = np.corrcoef(im.ravel(),ref.ravel())[0,1] if im.std()>0 else np.nan
        data = dict(mae_photo=ev.mae(im,ref),correlation=rnd(corr),sharpness=rnd(sharp),
                    sharpness_ratio=rnd(sharp/high),detail_error=rnd(abs(sharp-high)),
                    temporal_mae=None,flicker_mae=None,flow_support=None,pole=tracks.get(k),motion=None)
        if k!="reference":
            data["motion"] = motion(src,target,imgs["reference"],im)
        if previous:
            xy,ok = flows["original" if k=="reference" else "target"]
            data["flow_support"] = rnd(ok.mean())
            data["temporal_mae"] = ev.mae(previous[k],im)
            if ok.mean()>=.25:
                data["flicker_mae"] = ev.mae(remap(previous[k],xy),im,ok)
        row[k] = data
    return row


def gain(metric,base):
    return rnd(100*(1-metric/base)) if metric is not None and base else None


def summary(rows,name,control):
    blockers = []
    def check(ok,label):
        if not ok:
            blockers.append(label)
    motions = [r[name]["motion"] for r in rows if r[name]["motion"]["reliable"]]
    ratio = med(s["retention"] for s in motions)
    check(control,"invalid_reference")
    check(len(motions)>=6,"insufficient_motion_support")
    check(ratio is not None and .55<=ratio<=1.45,"displacement_outside_0.55_1.45")
    post = [r[name]["pole"] for r in rows if r[name]["pole"]]
    p = next(r[name]["pole"] for r in rows if r["raw"]==58)
    check(p["reliable"] and p["target_error_px"] is not None and p["target_error_px"]<=7,
          "raw058_axis_error_or_missing")
    check(p["retained"] is not None and .55<=p["retained"]<=1.45,"raw058_retention")
    check(p["width_px"] and p["target_width_px"] and .65<=p["width_px"]/p["target_width_px"]<=1.4
          and p["p95_px"]<=4 and p["gap_px"]<=30,"raw058_shape")
    check(p["old_site_bright"] is not None and p["old_site_bright"]<=.30,"raw058_old_site_bright")
    jumps = [abs(a["axis_residual_px"]-b["axis_residual_px"]) for a,b in zip(post,post[1:])
             if all(t["reliable"] and t["axis_residual_px"] is not None for t in (a,b))]
    check(len(jumps)>=4 and max(jumps)<=6,"shaft_jump_or_missing")
    def outlier(r,k):
        a,b,c = (r[label][k] for label in (name,"actual","reference"))
        return None in (a,b,c) or a>2*max(b,c)+1
    bad = [r["raw"] for r in rows[1:] if outlier(r,"temporal_mae")]
    flicker = [r["raw"] for r in rows[1:] if outlier(r,"flicker_mae")]
    check(not bad,"frame_jump")
    def median(field,key=name):
        return med(r[key][field] for r in rows)
    al = median("flicker_mae")
    floors = [median("flicker_mae",k) for k in ("actual","reference")]
    check(not flicker and al is not None and None not in floors and al<=1.5*max(floors)+.5,"aligned_flicker")
    err = median("detail_error")
    return dict(supported=len(motions),displacement_ratio=ratio,median_epe=med(s["epe_px"] for s in motions),
                pole58_error_px=p["target_error_px"],pole58_retained=p["retained"],
                pole_pairs=len(jumps),pole_jump_px=rnd(max(jumps)) if jumps else None,
                temporal_mae=median("temporal_mae"),jump_raw=bad,flicker_mae=al,flicker_raw=flicker,
                sharpness_ratio=median("sharpness_ratio"),detail_error=err,
                detail_vs_native_pct=gain(err,median("detail_error","native")),
                detail_vs_input_native_pct=gain(err,med(r["native_input_detail_error"] for r in rows)),
                flicker_vs_native_pct=gain(al,median("flicker_mae","native")),
                candidate=not blockers,reasons=blockers)


def load(root):
    manifest = read(root/"complete.json")
    require(manifest["verified"] and manifest["checkpoint"]==MODEL and manifest["case"]=="right025"
            and manifest["camera"]=="front_left" and manifest["region"]==list(BOX)
            and manifest["indices"]==list(IDS)
            and ((manifest.get("cadence",1)==1 and manifest["endpoint_padding"]==[52,52]) or
                 (manifest.get("cadence")==4 and manifest["endpoint_padding"]==[25,28]
                  and manifest["padding_mode"]=="reflect_four" and manifest.get("readout")==list(range(27,92,4))) or
                 (manifest.get("cadence")==7 and manifest["endpoint_padding"]==[1,1]
                  and manifest["padding_mode"]=="repeat_seven" and manifest.get("readout")==list(range(4,117,7))))
            and manifest["temporal_grid"]==121 and manifest["steps"]==12 and manifest["seed"]==0
            and not manifest["official_full_run"] and len(manifest["files"])==170
            and sorted(r["role"] for r in manifest["calls"])==sorted(ALL)
            and all(r["finite_steps"]==12 for r in manifest["calls"]),"Wrong sequence")
    items = {(r["stage"],r["role"],r["raw"]):r for r in manifest["files"]}
    require(len(items)==170,"Duplicate frame")
    plan = read(ev.HERE/"quick_qwen_clip01/composite/complete.json",manifest["composition"])
    require(plan["verified"] and plan["frames"]==17 and plan["checkpoint"]==MODEL,"Unverified source")
    sources = {r["raw"]:r["source"] for r in plan["rows"]}
    for i in IDS:
        a = q.bindings(i)
        physical,logged = a["actual"]["condition"],a["reference"]["condition"]
        sources_i = dict(reference=a["reference"]["source"],actual=a["actual"]["source"],
                         native=physical,warp=a["warp"]["source"],qwen=sources[i])
        imgs = {"original":ev.rgb(logged)[CROP]}
        for key in ALL:
            for stage in ("inputs","outputs"):
                file = f"{stage}/{key}/raw{i:03d}.png"
                rec = items[stage,key,i]
                require(rec["file"]==file,"Changed crop path")
                im = png(root/file,rec["sha256"],size=BOX[2:])
                require(digest(im.tobytes())==rec["rgb_sha256"],"Crop pixels")
                if stage=="inputs":
                    source = sources_i[key]
                    cond = logged if key=="reference" else physical
                    require(rec["source"]==source["rgb_sha256"] and rec["condition"]==cond["rgb_sha256"]
                            and np.array_equal(ev.rgb(source)[CROP],im),"Wrong input or condition")
                    if key=="reference":
                        imgs["photo"] = im
                    if key=="native":
                        imgs["target"] = im
                else:
                    require(rec["rgb_sha256"]!=items["inputs",key,i]["rgb_sha256"],"Copied crop")
                    imgs[key] = im
        yield i,imgs


def main(root: Path):
    root = Path(root).resolve(strict=True)
    checksum = sha(root/"complete.json")
    previous,rows = None,[]
    for i,images in load(root):
        rows.append(row_metrics(i,images,previous))
        previous = images
    controls = next(r for r in read(root/"complete.json")["calls"] if r["role"]=="reference")
    check = controls["checks"]
    valid = (controls["control_valid"] and [r["raw"] for r in check]==list(IDS)
             and all(r["mae"]<17 and r["pearson"]>.78 for r in check))
    for r,row in zip(check,rows):
        ref = row["reference"]
        require(ref["correlation"] is not None and abs(r["mae"]-ref["mae_photo"])<.001
                and abs(r["pearson"]-ref["correlation"])<.001,"Control score mismatch")
    stats = {name:summary(rows,name,valid) for name in ROLES}
    result = dict(case="right025",camera="front_left",checkpoint=MODEL,region=BOX,verified=True,
                  count=len(rows),stats=stats,rows=rows,control_valid=valid,complete_sha256=checksum,
                  code=sha(__file__),shaft_code=sha(shaft.__file__),motion_code=sha(ev.motion.__file__),
                  formal=False,cross_view_checked=False,visual_acceptance=False,
                  criteria=dict(reference="MAE<17 and correlation>0.78 for every reference crop",
                    motion=">=6 reliable frames and median signed motion retention within [0.55,1.45]",
                    pole="raw058 median absolute target error <=7 px and retention within [0.55,1.45]",
                    flicker="35K bidirectional flow consistency <1.5 px and native RGB error <8, >=25% support. "
                            "Limit each step to 2x max(actual,reference)+1 and median to 1.5x max of medians+0.5.",
                    detail="Absolute difference of mean grayscale high-pass magnitude from original photo, "
                           "Gaussian sigma 1.5. Positive improvement relative to native ReCam is closer. "
                           "No shifted-view RGB truth. Geometry and temporal screening only."))
    require(sha(root/"complete.json")==checksum,"Changed source during scoring")
    ev.save(root/"score.json",result)
    print(json.dumps(stats,allow_nan=False))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
