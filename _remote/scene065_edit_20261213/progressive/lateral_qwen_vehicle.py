"""Extract a10 alone from the 35K scene for the left raw145 appearance probe."""
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image
from tri_observation import Scene, png, NATIVE, digest, read, sha, MODEL, require

HERE = Path(__file__).resolve().parent
OUT = HERE/"quick_qwen01/vehicle"
CAM = "front_left"
TAG, REF = 11, 146
RAW = HERE/"gpu_runs/right025_full01/native/right025"/CAM
PROMPT = ("Restore only the dark four-door sedan in image one. Keep its exact 2D position, scale, "
          "viewpoint, outline and orientation, front facing left. Use image two only as appearance reference "
          "for this same car. Restore glossy near-black navy paint, natural windows, two silver wheels, "
          "front grille and headlights. Remove cyan and blue colour artifacts. Keep the flat neutral gray "
          "background unchanged. No shadow, road, text or added elements.")


def export():
    from lateral_surface import Bank, Frame, cpu_backend
    scene = Scene("right025")
    require(scene.owner_ids["a10"] == TAG and REF not in (39,58,77,145), "Actor identity")
    prior = read(RAW/"complete.json")
    require(prior["checkpoint"]==MODEL, "35K identity")
    summary = {}
    for i in (39,58,77,145,REF):
        r = prior["rows"][i]
        scene.calibration(i,CAM,r)
        owner = png(RAW/f"raw{i:03d}/owner.png",r["files"]["owner.png"],True,NATIVE)
        v = scene.photos[i,CAM]
        labels = png(v["instance"],v["input_sha256"]["instance"],True,NATIVE)
        summary[i] = dict(visible=int((owner==TAG).sum()),annotation=int((labels==TAG).sum()))
    data = {"right025":(RAW,prior["rows"])}
    f,ref = [Frame(scene,i,data) for i in (145,REF)]
    require(np.array_equal(f.tags,f.owner["right025"]) and np.array_equal(f.base,f.native["right025"])
            and ref.v["train"] and ref.v["raw"]==REF, "Wrong pose or reference")
    be,bank = cpu_backend.Backend(0),Bank()
    require(be.frame.threads==1 and TAG in be.tags, "CPU renderer")
    f.dynamic(bank,be,[TAG])
    be.frame.sky.fill(0.)
    movement = {TAG:f.model[TAG] @ np.linalg.inv(bank.rest[TAG])}
    rgb,depth,alpha,owner = be.frame.render(f.T@np.linalg.inv(be.T),movement,(be.tags|{0})-{TAG})
    rgb=rgb[:,:,::-1].copy()
    require(np.isfinite(alpha).all() and alpha.max()<=1.001 and (owner==TAG).any(),"Independent render")
    rgb[alpha<.001]=0
    canvas = np.clip(np.rint(rgb+(1-alpha[:,:,None])*127),0,255).astype("uint8")
    canvas[alpha<.01] = 127
    valid = (f.tags==TAG)&(owner==TAG)&(alpha>.5)
    require(valid.sum()>.97*summary[145]["visible"],"Visibility")
    weights = np.minimum(alpha,cv2.distanceTransform(valid.astype("uint8"),cv2.DIST_L2,3)/2.)
    weights = np.rint(weights.clip(0,1)*255).astype("uint8")
    crop = (81,158,273,254)
    refbox = (61,159,253,255)
    ref_support = (ref.label==TAG)&(ref.tags==TAG)
    reference = np.where(ref_support[:,:,None],ref.rgb,127).astype("uint8")
    def model(im,box):
        return np.asarray(Image.fromarray(im).crop(box).resize((768,384),Image.Resampling.LANCZOS))
    out = dict(verified=True,case="right025",camera=CAM,actor="a10",raw=145,reference_raw=REF,
               checkpoint=MODEL,canvas=[768,384],native_crop=crop,reference_crop=refbox,coverage=summary,
               visible=int(valid.sum()),core_native_mae=f.replay,model_pose=f.model[TAG].tolist(),
               T_map_camera=f.T.tolist(),K=f.K.tolist(),reference_photo_sha256=ref.v["input_sha256"]["image"],
               native_sha256=prior["rows"][145]["files"]["native.png"],prompt=PROMPT,files={})
    OUT.mkdir(parents=True,exist_ok=True)
    for name,image in (("input",model(canvas,crop)),("reference",model(reference,refbox)),
                       ("alpha",np.rint(alpha*255).astype("uint8")),("mask",weights),("independent",canvas)):
        p=OUT/(name+".png")
        with p.open("xb") as stream:
            Image.fromarray(image).save(stream,"PNG")
        out["files"][name]=dict(path=str(p),sha256=sha(p),rgb_sha256=digest(image.tobytes()))
    with (OUT/"manifest.json").open("x") as stream:
        json.dump(out,stream,indent=2,allow_nan=False)
    print(out["files"],out["visible"],sha(OUT/"manifest.json"))


PIN = "c89a91deac2aa3c47be6a9f61335811ab1e2a81d08838f99be2eac893220e236"


def image(x):
    if isinstance(x,(str,Path)):
        with Image.open(x) as f:
            require(f.mode=="RGB","Expected RGB")
            x = np.asarray(f)
    x = np.asarray(x)
    require(x.ndim==3 and x.shape[2]==3 and x.dtype==np.uint8,"Expected uint8 RGB")
    return x


def foreground(crop,target):
    """Conservative shape gate on neutral backing. Do not move model pixels."""
    border = np.vstack([crop[0],crop[-1],crop[:,0],crop[:,-1]])
    neutral = np.median(border,0)
    fg = np.max(abs(crop.astype(float)-neutral),2)>22
    fg = cv2.morphologyEx(fg.astype("uint8"),cv2.MORPH_CLOSE,np.ones((3,3),"uint8"))
    fg = cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((3,3),"uint8"))
    contours,_ = cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    layer = np.zeros_like(fg)
    if contours:
        cv2.drawContours(layer,[max(contours,key=cv2.contourArea)],-1,1,-1)
    layer = layer>0
    intersect = int((layer & target).sum())
    iou = intersect / (layer|target).sum()
    coverage = intersect / target.sum()
    delta = (np.mean(np.argwhere(layer),0)-np.mean(np.argwhere(target),0))[::-1] if layer.any() else None
    ok = (delta is not None and abs(delta[0])<=7 and abs(delta[1])<=5 and iou>=.66 and coverage>=.78)
    shape = dict(iou=round(float(iou),4),coverage=round(float(coverage),4),
                 centroid_delta_xy=None if delta is None else delta.round(3).tolist(),
                 background_rgb=neutral.tolist(),accepted=bool(ok))
    return layer,shape


def appearance(rgb,truth,mask):
    values = rgb[mask].astype(float)
    r,g,b = values.T
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    grad = np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))/8
    return dict(mae=round(float(abs(values-truth[mask]).mean()),4),
                cyan_pct=round(float(((g-r>40)&(b-r>40)).mean()*100),4),
                black_pct=round(float((r<=3).mean()*100),4),
                mean_rgb=values.mean(0).round(3).tolist(),gradient=round(float(grad[mask].mean()),4))


def compose(base,prediction):
    """Return native 480x320 RGB and JSON metrics. Only original a10 ownership may change.

    Use after static recomposition. The target photograph is opened for scoring
    after the output is fixed. It is never a source of generated vehicle RGB.
    """
    release = read(OUT/"manifest.json",PIN)
    ev = release["files"]
    require(release["checkpoint"]==MODEL and release["actor"]=="a10" and
            release["reference_raw"]==REF and release["raw"]==145 and
            all(sha(r["path"])==r["sha256"] for r in ev.values()),"Vehicle provenance")
    scene = Scene("right025")
    p = RAW/"raw145"
    record = read(p/"receipt.json")
    scene.calibration(145,CAM,record)
    mask = png(OUT/"mask.png",ev["mask"]["sha256"],True,NATIVE)
    owner = png(p/"owner.png",record["files"]["owner.png"],True,NATIVE)==TAG
    src = png(p/"native.png",release["native_sha256"],size=NATIVE)
    before,pred = image(base),image(prediction)
    require(before.shape==src.shape and np.array_equal(before[owner],src[owner])
            and not mask[~owner].any() and int((mask>0).sum())==release["visible"],"Masked input changed")
    h,w = pred.shape[:2]
    require(abs(w/h-2)<.08 and h>=96,"Unexpected Qwen aspect")
    x0,y0,x1,y1 = release["native_crop"]
    region = np.s_[y0:y1,x0:x1]
    crop = np.array(Image.fromarray(pred).resize((x1-x0,y1-y0),Image.Resampling.LANCZOS))
    support,shape = foreground(crop,mask[region]>0)
    alpha = (mask[region].astype(float)/255)*support
    out = before.copy()
    if shape["accepted"]:
        out[region] = np.rint(before[region]*(1-alpha[:,:,None])+crop*alpha[:,:,None]).clip(0,255).astype("uint8")
    diff = np.any(out!=before,axis=2)
    require(not diff[~owner].any() and not diff[mask==0].any(),"Foreground spill")
    v=scene.photos[145,CAM]
    truth = png(v["image"],v["input_sha256"]["image"],size=NATIVE)
    metrics = dict(actor="a10",raw=145,reference_raw=REF,checkpoint=MODEL,manifest_sha256=PIN,
                   pred_rgb_sha256=digest(pred.tobytes()),output_rgb_sha256=digest(out.tobytes()),
                   shape=shape,applied=bool(diff.any()),fallback=not shape["accepted"],
                   changed=int(diff.sum()),owner_n=int(owner.sum()),outside=int(diff[~owner].sum()),
                   native=appearance(src,truth,owner),output=appearance(out,truth,owner),
                   photo=appearance(truth,truth,owner),visual_acceptance=False)
    metrics["candidate"] = (metrics["applied"] and metrics["output"]["mae"]<metrics["native"]["mae"]
                            and metrics["output"]["cyan_pct"]<metrics["native"]["cyan_pct"])
    return out,metrics


if __name__=="__main__":
    export()
