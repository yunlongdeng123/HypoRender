"""Same-exposure photo reprojection probe for right025/front_left.

Copy into a fresh progressive/lateral_warp01, run there with drivingeditor
Python -Bu, CUDA_VISIBLE_DEVICES="" and OMP/BLAS limited to one thread.
Only source stills are produced. No ReCam inference or change to an edit.
"""
from pathlib import Path
import copy
import json
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT/"lane_render01")]
import lane_render as lr
from tri_observation import digest, read, sha, png, NATIVE, MODEL, require
from tri_audit import processed
import lateral_quality as motion
import lateral_assess as pole
import lateral_surface as surf

CASE, CAM = "right025", "front_left"
SAMPLE = (*range(54,60), 20, 39, 71, 77, 96, 145)
PIN = "7a5441f15b09ba3e3efa7d31056cd80f11301cb15bc1016fb10866d41468dcc9"
PAIRS = {0:"d54d4c29781c930706271cda1b858371e1ed5b62095406b3d2f86bdc997e03b9",
         78:"c090eba3ce67e8c2b083981d86c760f31783b379d77fb3f684223c8b937f54e5"}
Y, X = np.indices((320,480))
XY = np.stack((X,Y),axis=-1)
SCALE = np.array([832/480,555/320])
cv2.setNumThreads(1)


def fraction(mask, support=None):
    a = mask if support is None else mask[support]
    return pole.rnd(a.mean()) if a.size else None


def stats(a):
    r = np.asarray(a)
    return dict(n=int(r.size), median=pole.rnd(np.median(r)) if r.size else None,
                p90=pole.rnd(np.percentile(r,90)) if r.size else None)


def project(uv, depth, K, transform):
    # Camera-axis z in metres, integer raster coordinates are pixel centres.
    rays = (uv-K[:2,2])/np.diag(K)[:2]
    xyz = np.concatenate((rays,np.ones((*rays.shape[:-1],1))),axis=-1)
    p = (xyz*depth[...,None]) @ transform[:3,:3].T + transform[:3,3]
    dest = p[...,:2]/np.maximum(.2,p[...,2:])*np.diag(K)[:2] + K[:2,2]
    return dest, p[...,2]


def fetch(a, xy, mode=cv2.INTER_LINEAR):
    return cv2.remap(a, xy.astype(np.float32), None, mode)


def foreground(be, axis):
    # Private in-memory opacity column. The loaded 35K asset is read-only.
    f = copy.copy(be.frame)
    rel = f.raw[:,:3] - (axis[0]-f.origin[:3,3]).astype("f")
    close = np.linalg.norm(rel[:,:2]-rel[:,2:]*axis[1,:2],axis=1) < .38
    f.raw = f.raw.copy()
    f.raw[~close,3] = 0
    return f


def geometry(view, T, be=None, cylinder=None, isolate=None):
    z = view["depth"].copy()
    owner = view["owner"].astype(np.int16)
    valid = (z>.5) & (view["alpha"]>=.68)
    tube = np.zeros_like(valid)
    if cylinder is not None:
        # Full alpha-weighted depth mixes sky, post and the background.
        # Intersect the calibrated cylinder only where the isolated 35K
        # layer agrees in depth and the full raster has no nearer blocker.
        axis = np.asarray(cylinder["axis"])
        y,x,_,metric,_,visible = surf.shaft_geometry(
            SimpleNamespace(K=view["K"]),T,axis,cylinder["diameter_m"])
        _,isolated,alpha,_ = isolate.render(T@np.linalg.inv(be.T),{},be.tags)
        visible &= ((np.abs(isolated[y,x]-metric)<.60) & (alpha[y,x]>.08)
                    & (z[y,x]>metric-.25) & (owner[y,x]==0))
        tube[y,x] = True
        # A mixed pixel grazing the old shaft cannot donate background.
        valid[cv2.dilate(tube.astype("uint8"),np.ones((5,5),"uint8"))>0] = False
        valid[y,x] = visible
        z[y[visible],x[visible]] = metric[visible]
        owner[tube] = -1  # local support ID only, does not change the scene
    return SimpleNamespace(z=z, valid=valid, owner=owner, tube=tube, K=view["K"], T=T)


def warp(src, dst, photo, repair):
    """Pull colours only after a forward visibility and reciprocal depth test."""
    d = np.linalg.inv(dst.T)@src.T
    K = src.K
    forward, z1 = project(XY,src.z,K,d)
    backward, z0 = project(XY,dst.z,K,np.linalg.inv(d))
    x,y = np.rint(forward).astype(int).transpose(2,0,1)
    visible = src.valid & (x>=0) & (x<480) & (y>=0) & (y<320) & (z1>.5)
    zbuffer = np.full(z0.shape,np.inf)
    np.minimum.at(zbuffer,(y[visible],x[visible]),z1[visible])
    supported = dst.valid & (z0>.5) & (abs(zbuffer-dst.z)<.20+.025*dst.z)
    # Verify all four bilinear taps, including owner agreement. Forbid
    # colour pooling across depth edges and foreground/background mixtures.
    floor = np.floor(backward).astype(int)
    for ox,oy in ((0,0),(0,1),(1,0),(1,1)):
        x,y = (floor+[ox,oy]).transpose(2,0,1)
        supported &= (x>=0)&(x<480)&(y>=0)&(y<320)
        x,y = x.clip(0,479),y.clip(0,319)
        supported &= (src.valid[y,x] & (src.owner[y,x]==dst.owner)
                      & (abs(src.z[y,x]-z0)<.18+.032*z0))
    cycle,_ = project(backward,fetch(src.z,backward),K,d)
    residual = np.linalg.norm((cycle-XY)*SCALE,axis=-1)
    supported &= residual<.9
    if np.max(abs(d-np.eye(4)))<1e-8:
        # Identical rays are already photographed even for sky or sky margins.
        supported[:] = True
        forward = backward = XY.astype(float)
        residual[:] = 0
    rgb = repair.copy()
    rgb[supported] = fetch(photo,backward)[supported]
    require(np.array_equal(rgb[~supported],repair[~supported]),"Uncovered pixel changed")
    output = processed(rgb).copy()
    mask = processed(supported.astype("uint8")*255, owner=True)>0
    condition = processed(repair)
    output[~mask] = condition[~mask]
    require(np.array_equal(output[~mask],condition[~mask]),"Canvas fallback changed")
    # Round trip on joint support. This measures interpolation loss, not
    # target-view accuracy. Include only footprints wholly on transferred RGB.
    common = src.valid & (fetch(supported.astype("f"),forward)>.999)
    rev = fetch(rgb,forward)
    mae = np.abs(rev.astype(float)-photo).mean(2)
    return output,mask,supported,forward,dict(
        photo_fraction=fraction(mask), static_fraction=fraction(supported,dst.owner==0),
        vehicle_fraction=fraction(supported,dst.owner>0), shaft_fraction=fraction(supported,dst.tube),
        fallback_pixels=int((~mask).sum()), fallback_changed=0,
        transfer_cycle_px=stats(residual[supported]), roundtrip_mae=fraction(mae,common),
        roundtrip_n=int(common.sum()))


def lidar_residual(lidar,src,dst,forward,support,photo,result,mask):
    # Sparse depth is never used to accept individual RGB correspondences.
    # The shaft axis does have LiDAR priors, so evaluate non-shaft rays here.
    pts = (lidar>1)&(lidar<60)&src.valid&~src.tube
    pts &= (fetch(support.astype("f"),forward)>.999)
    measured,_ = project(XY[pts],lidar[pts],src.K,np.linalg.inv(dst.T)@src.T)
    error = np.linalg.norm((measured-forward[pts])*SCALE,axis=-1)
    # Independent, unseeded search of actual texture motion. Only count
    # unique photo patches near an observed range, on transferred pixels.
    u,v = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (photo,result)]
    covered = cv2.boxFilter(mask.astype("f"),-1,(13,13))
    points = cv2.goodFeaturesToTrack(u,650,.002,7,blockSize=5)
    ratios,errors = [],[]
    for p in ([] if points is None else np.rint(points[:,0]).astype(int)):
        if not (7<=p[0]<825 and 7<=p[1]<473):
            continue
        pixel = (p+[.5,38.5])/SCALE-.5
        x,y = np.rint(pixel).astype(int)
        if src.tube[y,x]:
            continue
        patch = lidar[y-2:y+3,x-2:x+3]
        ok = (patch>1)&(patch<60)
        if ok.sum()<3 or np.ptp(patch[ok])>.07*np.median(patch[ok]):
            continue
        delta = (project(pixel,np.median(patch[ok]),src.K,np.linalg.inv(dst.T)@src.T)[0]-pixel)*SCALE
        if np.linalg.norm(delta)<2.5:
            continue
        q = motion._track(u,v,p,reach=(46,18))
        if q is None or covered[tuple(np.rint(q).astype(int)[::-1])]<.80:
            continue
        ratios.append((q-p)@delta/(delta@delta))
        errors.append(np.linalg.norm(q-p-delta))
    return stats(error),dict(retention=stats(ratios),error_px=stats(errors))


def shaft_scores(i, images, mask, cylinder, K, Ts):
    tracks = {k:pole.tracks(rgb,pole.ROI[i]) for k,rgb in images.items()}
    p, w = tracks["photo"]
    x, width = tracks["warp"]
    a,b = tracks["native0"][0],tracks["target"][0]
    ok = np.isfinite(p+x+a+b) & (abs(b-a)>4)
    centres = [surf.shaft_xy(SimpleNamespace(K=K),t,np.array(cylinder["axis"]))[0] for t in Ts]
    expect = np.interp((pole.Y+38.5)/SCALE[1]-.5,np.arange(320),centres[1]-centres[0])*SCALE[0]
    # Excess brightness at the old shaft centre, outside the new shaft.
    # Compare against the same locations in photo and repair, not shifted GT.
    col = np.arange(832)
    old = (abs(col-p[:,None])<.35*w[:,None]) & (abs(col-(p+expect)[:,None])>w[:,None]*.55+2)
    def bright(im):
        r,g,b = im[pole.Y].astype(float).transpose(2,0,1)
        return .9*r+.3*g-.2*b >= 145
    roi = old & bright(images["photo"])
    def metric(name):
        return fraction(bright(images[name]),roi)
    shape = pole.morphology(tracks["warp"])
    return dict(motion_n=int(ok.sum()), retention=stats(((x-p)[ok]/(b-a)[ok])),
        photo_shift_px=stats((x-p)[ok]), native_expected_px=stats((b-a)[ok]),
        cylinder_error_px=stats(abs(x-p-expect)[ok]), shape=shape,
        photo_shape=pole.morphology(tracks["photo"]), width_change_px=stats(abs(width-w)[ok]),
        naive_shape=pole.morphology(tracks["naive"]),
        old_n=int(roi.sum()),old_bright_warp=metric("warp"),old_bright_repair=metric("repair"),
        old_bright_naive=metric("naive"),
        old_bright_added=int((roi & bright(images["warp"]) & ~bright(images["repair"])).sum()),
        old_photo_support=fraction(mask[pole.Y],roi))


def preview(items,path):
    names = "photo","naive","repair","warp","support"
    out = Image.new("RGB",(72+len(names)*142,len(items)*346+26),"#101922")
    text = ImageDraw.Draw(out)
    for j,k in enumerate(names):
        text.text((142*j+82,6),k,fill="white")
    for row,(i,views) in enumerate(items):
        u = pole.ROI[i]
        for j,k in enumerate(names):
            tile = Image.fromarray(views[k][:,u-70:u+70]).resize((100,343),Image.Resampling.LANCZOS)
            out.paste(tile,(j*142+82,row*346+26))
        text.text((6,26+row*346+130),f"raw{i:03d}",fill="white")
    out.save(path)


def run(out,indices):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    out.mkdir(parents=True,exist_ok=False)
    native = ROOT/"gpu_runs/right025_full01/native"/CASE/CAM
    surface = read(ROOT/"lateral_surface01"/CASE/CAM/"complete.json",PIN)
    prior = read(native/"complete.json",surface["native_sha256"])
    audit = read(surface["review"],surface["review_sha256"])
    require(surface["verified"] and audit["verified"] and not surface["recam"]
            and surface["script_sha256"]==sha(surf.__file__)
            and surface["checkpoint"]==prior["checkpoint"]==MODEL
            and surface["camera"]==prior["camera"]==CAM and surface["case"]==prior["case"]==CASE,
            "Native or repair release mismatch")
    cylinders = {r["raw"]:r["cylinder"] for r in audit["pole"]["rows"][CASE]}
    pairs = {st:read(ROOT/"lateral_surface02"/CASE/CAM/str(st)/"pair.json",pin)
             for st,pin in PAIRS.items()}
    route = lr.Route(ROOT/"lane_render01/tri_lane_change.json")
    worker = lr.TimedRig(route,0,HERE)
    rows,tiles = [],[]
    try:
        for i in indices:
            start = 0 if i<121 else 78
            pair = pairs[start]["rows"][i-start]
            rep = surface["rows"][i]
            rec = prior["rows"][i]
            path = native/f"raw{i:03d}"
            v = route.views[i,"CAM_FRONT_LEFT"]
            require(rec==read(path/"receipt.json") and rep["raw"]==rec["raw"]==pair["raw"]==i
                    and rep["native_sha256"]==rec["files"]["native.png"] and rep["sha256"]==pair["input_sha256"]
                    and pair["ego_delta_m"]==rec["edit"]["ego_delta"]
                    and rec["edit"]["a9_delta"]==[0.]*3 and rec["edit"]["delete"] is None
                    and abs(v["timestamp_s"]-pair["source_timestamp_s"])<1e-7,"Input identity")
            D = lr.translation(pair["ego_delta_m"])
            route.states[CASE,i] = D@route.original[i], D, 0.
            original,target = worker.query(i),worker.query(i,CASE)
            require(original["actors"]==target["actors"] and original["shadow"]==target["shadow"]
                    and original["exposure"]==target["exposure"]==rec["exposure"]
                    and np.max(abs(original["T_map_camera"]-pair["source_T"]))<1e-8
                    and np.max(abs(target["T_map_camera"]-pair["target_T"]))<1e-8
                    and np.max(abs(target["T_map_camera"]-rec["camera"]))<1e-8
                    and np.max(abs(target["K"]-rec["K"]))<1e-8,"Wrong timed camera or traffic")
            photo = png(v["image"],v["input_sha256"]["image"],size=NATIVE)
            repair = png(rep["path"],rep["sha256"],size=NATIVE)
            require(np.array_equal(processed(photo),pole.pixels(pair["source"]))
                    and np.array_equal(processed(repair),pole.pixels(pair["condition"])),"Wrong crop")
            rois = {}
            errors = {}
            for key,view,label in (("base",original,"native0"),("native",target,"target")):
                actual = png(path/(key+".png"),rec["files"][key+".png"],size=NATIVE)
                e = abs(actual.astype(float)-view["rgb"])
                require(e.mean()<.12 and np.percentile(e,99.9)<=6,"CPU render drift")
                errors[key]=pole.rnd(e.mean())
                rois[label]=processed(actual)
            T = lr.na.gpu.calibration(v)[1]
            Ts = [T,D@T]
            cyl = cylinders.get(i)
            be = worker.backend
            iso = foreground(be,np.array(cyl["axis"])) if cyl else None
            src,dst = [geometry(view,t,be,cyl,iso) for view,t in zip((original,target),Ts)]
            del iso
            result,mask,support,forward,metrics = warp(src,dst,photo,repair)
            require(sha(v["depth"])==v["input_sha256"]["depth"],"LiDAR changed")
            with np.load(v["depth"],allow_pickle=False) as lidar:
                metrics["lidar_nonshaft_px"],metrics["photo_tracks"]=lidar_residual(
                    lidar["depth"],src,dst,forward,support,processed(photo),result,mask)
            rois.update(photo=processed(photo),repair=processed(repair),warp=result)
            if pair["same_pose"]:
                require(np.array_equal(result,rois["photo"]),"Identity drift")
            flow = motion.evaluate(rois["native0"],rois["target"],rois["photo"],result,CAM,i)
            flow.pop("pole")
            if i in pole.ROI:
                uv,_=project(XY,target["depth"],src.K,np.linalg.inv(T)@Ts[1])
                rois["naive"]=processed(fetch(photo,uv))
                metrics["pole"] = shaft_scores(i,rois,mask,cyl,src.K,Ts)
                rois["support"] = np.where(mask[...,None],result,result//4)
                tiles.append((i,rois))
            file = out/f"raw{i:03d}.png"
            Image.fromarray(result).save(file)
            img_sha = sha(file)
            require(np.array_equal(result,png(file,img_sha)),"Staged image drift")
            row = dict(raw=i,path=str(file),sha256=img_sha,rgb_sha256=digest(result.tobytes()),
                       condition_sha256=pair["condition"]["sha256"],photo_sha256=pair["source"]["sha256"],
                       target_T=pair["target_T"],source_T=pair["source_T"],source_timestamp_s=v["timestamp_s"],
                       same_pose=pair["same_pose"],actor_sha256=original["actors"],
                       cpu_rgb_mae=errors,flow=flow,**metrics)
            rows.append(row)
            print(i,metrics["photo_fraction"],metrics["shaft_fraction"],flow["retention"],
                  metrics["lidar_nonshaft_px"],flush=True)
    finally:
        worker.rt.b = worker.backend
        if hasattr(worker.rt,"temp"):
            worker.rt.temp.close()
    if tiles:
        preview(tiles,out/"preview.png")
    manifest = dict(verified=True,case=CASE,camera=CAM,checkpoint=MODEL,
        method="same_frame_visible_warp",recam=False,visual_verdict=None,
        scope="source stills only, no held-out target camera RGB",frames=len(rows),fps=10,
        script_sha256=sha(__file__) if Path(__file__).is_file() else None,
        renderer_sha256=sha(lr.__file__),surface_sha256=PIN,pairs_sha256=PAIRS,
        preview_sha256=sha(out/"preview.png") if tiles else None,rows=sorted(rows,key=lambda r:r["raw"]))
    (out/"complete.json").write_text(json.dumps(manifest,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    run(HERE/CASE/CAM,SAMPLE)
