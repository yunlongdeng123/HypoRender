"""Prepare 199 direct 832x480 reprojections in a fresh lateral_warp02.

Run with drivingeditor Python -Bu and CUDA_VISIBLE_DEVICES="" from that
directory. The earlier lateral_warp01 script and evidence remain immutable.
The source RGB is never resized. Native depth controls sampling and visibility.
"""
import os
import sys
import json
from pathlib import Path

import numpy as np
from PIL import Image
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"lateral_warp01"),str(ROOT)]
import lateral_warp as wx
from lateral_warp import (CASE, CAM, PAIRS, PIN, MODEL, NATIVE, SCALE, XY, lr, surf, pole,
                          motion, processed, digest, sha, png, require, read, stats, fraction)

PROBE = "10cb6872f56f2f92a645aa00eb17a32e7ae4839f848d9a46fb4a99534cb57137"
Y, X = np.indices((480,832))
CANVAS = np.stack((X,Y),axis=-1)
RASTER = (CANVAS+[.5,38.5])/SCALE-.5


def direct(src,dst,photo,condition,support):
    """Sample the original aligned canvas ONCE. Never filter across missing z."""
    nearest = lambda x: wx.fetch(x,RASTER,cv2.INTER_NEAREST)
    take = nearest(support.astype("uint8"))>0
    target_owner = nearest(dst.owner)
    # Bilinear inverse depth only where the four neighbours are validated
    # samples of the same layer. At transitions keep the centre sample.
    z = nearest(dst.z)
    include = support.astype("f")
    homogeneous = wx.fetch(include,RASTER)>.9999
    lo = cv2.erode(dst.owner,np.ones((3,3),"uint8"))
    hi = cv2.dilate(dst.owner,np.ones((3,3),"uint8"))
    homogeneous &= nearest(lo)==nearest(hi)
    inv = wx.fetch(include/np.maximum(.2,dst.z),RASTER)
    smooth = homogeneous & (abs(inv*z-1)<.025)
    z[smooth] = 1/inv[smooth]
    M = np.linalg.inv(src.T)@dst.T
    uv,expected = wx.project(RASTER,z,src.K,M)
    coords = (uv+.5)*SCALE-[.5,38.5]
    take &= ((coords[...,0]>=1)&(coords[...,0]<830)&(coords[...,1]>=1)&(coords[...,1]<478))
    # A cubic tap must not fetch another physical owner. Bilinear fallback
    # uses the same rule. Unsupported centres always keep the exact condition.
    def valid(offset):
        test = np.floor(coords)+offset
        q = ((test+[.5,38.5])/SCALE-.5).round().astype(int)
        x,y = q[...,0].clip(0,479),q[...,1].clip(0,319)
        return (src.valid[y,x] & (src.owner[y,x]==target_owner)
                & (abs(src.z[y,x]-expected)<.18+.032*expected))
    for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
        take &= valid([dx,dy])
    cubic = take.copy()
    for dx,dy in ((-1,-1),(-1,2),(2,-1),(2,2)):
        cubic &= valid([dx,dy])
    # Cover the remaining taps at boundaries as well.
    for dx,dy in ((-1,0),(-1,1),(2,0),(2,1),(0,-1),(1,-1),(0,2),(1,2)):
        cubic &= valid([dx,dy])
    out = condition.copy()
    out[take] = wx.fetch(photo,coords)[take]
    out[cubic] = wx.fetch(photo,coords,cv2.INTER_CUBIC)[cubic]
    require(np.array_equal(out[~take],condition[~take]),"Changed fallback RGB")
    # Sharpness compares the common interior, excluding fallback boundaries.
    def grad(rgb):
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        return np.hypot(*[cv2.Sobel(gray,cv2.CV_32F,dx,dy)/8 for dx,dy in ((0,1),(1,0))])
    cycle,_=wx.project(uv,wx.fetch(src.z,uv),src.K,np.linalg.inv(M))
    error = np.linalg.norm((cycle-RASTER)*SCALE,axis=-1)
    # Require reciprocal geometry again at final canvas resolution.
    take &= error<.9
    out[~take] = condition[~take]
    require(np.array_equal(out[~take],condition[~take]),"Changed canvas fallback")
    interior = cv2.erode(take.astype("uint8"),np.ones((5,5),"uint8"))>0
    source = wx.fetch(grad(photo),coords)
    ratio = grad(out)[interior].mean()/source[interior].mean()
    return out,take,dict(photo_fraction=fraction(take),cubic_fraction=fraction(cubic,take),
                         pole_fraction=fraction(take,target_owner==-1),
                         vehicle_fraction=fraction(take,target_owner>0),
                         confirmed=stats(error[take]),gradient_ratio=pole.rnd(ratio))


def identity_record(i,repaired,rec,raw,pair,route,v):
    require(rec==read(raw/"receipt.json") and rec["gold_error"]==0
            and repaired["raw"]==rec["raw"]==pair["raw"]==i and pair["camera"]==CAM
            and pair["key"]==f"raw{i:03d}" and abs(pair["timestamp_s"]-i/10)<1.e-7
            and repaired["native_sha256"]==rec["files"]["native.png"]==sha(raw/"native.png")
            and repaired["sha256"]==pair["input_sha256"]==sha(repaired["path"])
            and repaired["timestamp_us"]==route.frames[i]["timestamp_us"]
            and pair["ego_delta_m"]==rec["edit"]["ego_delta"]
            and rec["edit"]["a9_delta"]==[0.]*3 and rec["edit"]["delete"] is None
            and abs(v["timestamp_s"]-pair["source_timestamp_s"])<1e-7,"Raw identity")
    D = lr.translation(pair["ego_delta_m"])
    route.states[CASE,i] = D@route.original[i],D,0.
    require(np.max(abs(route.original[i][0]-pair["source_T"]))<1e-8
            and np.max(abs(D@route.original[i][0]-pair["target_T"]))<1e-8
            and np.max(abs(np.asarray(pair["target_T"])-rec["camera"]))<1e-8
            and np.max(abs(route.K[i][0]-rec["K"]))<1e-8
            and (np.linalg.norm(pair["ego_delta_m"])<1e-8)==pair["same_pose"],"Pose mismatch")


def file_record(file,rgb):
    return dict(path=str(file),sha256=sha(file),rgb_sha256=digest(rgb.tobytes()),width=832,height=480)


def align(worker,pair,photo,condition,out,tiles,rec,raw,v,cylinders):
    i = pair["raw"]
    original,target = worker.query(i),worker.query(i,CASE)
    require(original["actors"]==target["actors"] and original["shadow"]==target["shadow"]
            and original["exposure"]==target["exposure"]==rec["exposure"],"Timed scene mismatch")
    images = {"photo":photo,"repair":condition}
    cpu_mae = []
    for key,view,label in (("base",original,"native0"),("native",target,"target")):
        actual = png(raw/(key+".png"),rec["files"][key+".png"],size=NATIVE)
        e = abs(actual.astype(float)-view["rgb"])
        require(e.mean()<.12 and np.percentile(e,99.9)<=6,"CPU render drift")
        cpu_mae.append(pole.rnd(e.mean()))
        images[label] = processed(actual)
    T = lr.na.gpu.calibration(v)[1]
    Ts = [T,lr.translation(pair["ego_delta_m"])@T]
    be = worker.backend
    # For the approach, use the same surveyed shaft in the original map.
    # Its support, depth and occlusion are still checked for each exposure.
    cyl = cylinders.get(i,cylinders[58] if 40<=i<54 else None)
    iso = wx.foreground(be,np.array(cyl["axis"])) if cyl else None
    src,dst = [wx.geometry(view,t,be,cyl,iso) for view,t in zip((original,target),Ts)]
    del iso
    # Only use native reciprocity and support. Ignore the probe's RGB path.
    blank = np.zeros((320,480,3),"uint8")
    _,_,support,forward,_ = wx.warp(src,dst,blank,blank)
    result,mask,metrics = direct(src,dst,photo,condition,support)
    file = out/f"raw{i:03d}.png"
    mask_file = out/"mask"/file.name
    Image.fromarray(result).save(file)
    Image.fromarray(mask.astype("uint8")*255).save(mask_file)
    source = file_record(file,result)
    mask_sha = sha(mask_file)
    staged = png(file,source["sha256"])
    mask0 = png(mask_file,mask_sha,True)>0
    require(np.array_equal(staged,result) and np.array_equal(mask0,mask) and mask.any()
            and np.array_equal(staged[~mask0],condition[~mask0])
            and not np.array_equal(staged,condition),"Invalid staged source")
    metrics.update(fallback_pixels=int((~mask).sum()),fallback_changed=0,
                   mask_sha256=mask_sha,cpu_mae=cpu_mae,actor_sha256=original["actors"])
    if i in wx.SAMPLE or i in (42,47,50):
        require(sha(v["depth"])==v["input_sha256"]["depth"],"LiDAR mismatch")
        with np.load(v["depth"],allow_pickle=False) as lidar:
            metrics["lidar_nonshaft_px"],metrics["photo_tracks"]=wx.lidar_residual(
                lidar["depth"],src,dst,forward,support,photo,result,mask)
        flow = motion.evaluate(images["native0"],images["target"],photo,result,CAM,i)
        flow.pop("pole")
        metrics["flow"] = flow
    if i in pole.ROI:
        uv,_=wx.project(XY,target["depth"],src.K,np.linalg.inv(T)@Ts[1])
        images.update(warp=result,naive=wx.fetch(photo,(uv+.5)*SCALE-[.5,38.5]))
        images["naive"]=processed(images["naive"])
        metrics["pole"] = wx.shaft_scores(i,images,mask,cyl,src.K,Ts)
        images["support"] = np.where(mask[...,None],result,result//4)
        tiles.append((i,images))
    return source,metrics


def run(out,indices):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and sha(wx.__file__)==PROBE,"CPU only, pinned probe")
    surface = read(ROOT/"lateral_surface01"/CASE/CAM/"complete.json",PIN)
    native = ROOT/"gpu_runs/right025_full01/native"/CASE/CAM
    prior = read(native/"complete.json",surface["native_sha256"])
    audit = read(surface["review"],surface["review_sha256"])
    require(surface["verified"] and audit["verified"] and not surface["recam"]
            and surface["script_sha256"]==sha(surf.__file__)
            and surface["checkpoint"]==prior["checkpoint"]==MODEL
            and surface["camera"]==prior["camera"]==CAM and surface["case"]==prior["case"]==CASE,
            "Changed release")
    cylinders = {r["raw"]:r["cylinder"] for r in audit["pole"]["rows"][CASE]}
    pairs = {st:read(ROOT/"lateral_surface02"/CASE/CAM/str(st)/"pair.json",pin)
             for st,pin in PAIRS.items()}
    for st,p in pairs.items():
        require(p["surface_sha256"]==PIN and p["raw_start"]==st and p["frame_count"]==121
                and p["camera"]==CAM and p["case"]==CASE and p["checkpoint_sha256"]==MODEL,
                "Wrong condition window")
    for i in range(78,121):
        a,b = pairs[0]["rows"][i],pairs[78]["rows"][i-78]
        require(a["source"]==b["source"] and a["condition"]["sha256"]==b["condition"]["sha256"]
                and a["target_T"]==b["target_T"] and a["source_T"]==b["source_T"]
                and a["raw"]==b["raw"]==i,"Window overlap drift")
    out.mkdir(parents=True,exist_ok=False)
    (out/"mask").mkdir()
    route = lr.Route(ROOT/"lane_render01/tri_lane_change.json")
    worker = lr.TimedRig(route,0,HERE)
    rows,tiles = [],[]
    try:
        for i in indices:
            start = 0 if i<121 else 78
            pair = pairs[start]["rows"][i-start]
            repaired = surface["rows"][i]
            rec = prior["rows"][i]
            raw = native/f"raw{i:03d}"
            v = route.views[i,"CAM_FRONT_LEFT"]
            identity_record(i,repaired,rec,raw,pair,route,v)
            photo,condition = [pole.pixels(pair[k]) for k in ("source","condition")]
            require(np.array_equal(processed(png(v["image"],v["input_sha256"]["image"],size=NATIVE)),photo)
                    and np.array_equal(processed(png(repaired["path"],repaired["sha256"],size=NATIVE)),condition)
                    and photo.shape==condition.shape==(480,832,3),"Wrong canvas")
            if pair["same_pose"]:
                source,metrics = pair["source"],dict(photo_fraction=1.,fallback_pixels=0,fallback_changed=0)
            else:
                source,metrics = align(worker,pair,photo,condition,out,tiles,rec,raw,v,cylinders)
            row = dict(raw=i,source=source,photo_sha256=pair["source"]["sha256"],
                       condition_sha256=pair["condition"]["sha256"],input_sha256=pair["input_sha256"],
                       source_timestamp_s=pair["source_timestamp_s"],same_pose=pair["same_pose"],
                       pose_sha256=lr.digest([pair["source_T"],pair["target_T"]]),**metrics)
            rows.append(row)
            if i%5==0 or i in pole.ROI:
                print(i,row["photo_fraction"],row.get("gradient_ratio"),row.get("pole_fraction"),flush=True)
    finally:
        worker.rt.b = worker.backend
        if hasattr(worker.rt,"temp"):
            worker.rt.temp.close()
    if tiles:
        wx.preview(tiles,out/"preview.png")
    moved = [r["raw"] for r in rows if not r["same_pose"]]
    whole = [r["raw"] for r in rows]==list(range(199))
    require(not whole or moved==list(range(21,96)),"Unexpected edit support")
    release = dict(verified=whole,case=CASE,camera=CAM,checkpoint=MODEL,script_sha256=sha(__file__) if
                   Path(__file__).is_file() else None,probe_sha256=PROBE,renderer_sha256=sha(lr.__file__),
                   method="warp_to_surface_35k",route="scene065_lateral_warp_v1",recam=False,
                   frames=len(rows),fps=10,canvas=[832,480],moved=len(moved),pairs_sha256=PAIRS,
                   surface_sha256=PIN,preview_sha256=sha(out/"preview.png") if tiles else None,
                   rows=rows)
    (out/"complete.json").write_text(json.dumps(release,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    run(HERE/CASE/CAM,range(199))
