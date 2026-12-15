"""CPU probe: restore the projected cylinder in an existing ReCam frame.
Only the shifted native surface and this frame's generated texels are used.
Run in metric/progressive with the drivingeditor Python:
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B lateral_pole.py --method control
Replace control by actual (or surface) after a valid formal first window.
Every output directory is single-use. For a read-only repeat, evaluate(method)
returns the numeric record and 6 previews, including unencoded final RGB.

"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from lateral_assess import inputs, pixels, tracks, morphology, require, rnd, ROI, Y, CASE, CAM
from lateral_eval import HERE, MODEL, read, sha
from tri_observation import Scene, png, NATIVE
from tri_audit import processed


SURFACE = HERE/"lateral_surface01"/CASE/CAM
MANIFEST = "7a5441f15b09ba3e3efa7d31056cd80f11301cb15bc1016fb10866d41468dcc9"
NATIVE_DIR = HERE/"gpu_runs"/(CASE+"_full01")/"native"/CASE/CAM
H, W = 480, 832
X = np.arange(W, dtype=float)
YY = np.arange(H, dtype=float)


def projection(cal, fit):
    # Perspective centre of cylinder and projected tangents. The surface
    # calibration is frozen for all exposures and all compared variants.
    K, T = cal["K"], cal["T_map_camera"]
    axis = np.asarray(fit["axis"])
    p = (axis[0]-T[:3, 3]) @ T[:3, :3]
    r = axis[1] @ T[:3, :3]
    q = (YY-K[1,2])/K[1,1]
    h = (p[1]-p[2]*q)/(r[2]*q-r[1])
    z = p[2]+r[2]*h
    u = (p[0]+h*r[0])/z
    x = K[0,0]*u+K[0,2]
    n = r/np.linalg.norm(r)
    def perp(a):
        return a-(a@n)[...,None]*n
    ex = perp(np.array([1.,0.,0.]))
    v = perp(np.column_stack([u,q,np.ones_like(q)]))
    width = K[0,0]*fit["diameter_m"]/z/np.sqrt(ex@ex-(v@ex)**2/(v*v).sum(1))
    require(np.all((z>5)&(z<8)&(width>14)&(width<27)), "Untrusted projected shaft")
    return x, width, h, z


def frames(method):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU only")
    cv2.setNumThreads(1)
    scene = Scene(CASE)
    restore = read(SURFACE/"complete.json", MANIFEST)
    audit = read(SURFACE.parents[1]/"review.json", restore["review_sha256"])
    native = read(NATIVE_DIR/"complete.json", restore["native_sha256"])
    methods = {"surface":"lateral_surface02","actual":"lateral_actual01"}
    extra = [] if method=="control" else [f"{method}="+str(HERE/methods[method]/CASE/CAM/"0/formal/complete.json")]
    data, info = inputs(extra)
    for i, j in ROI.items():
        key = f"raw{i:03d}"
        a, b = native["rows"][i], restore["rows"][i]
        cal = scene.calibration(i, CAM, a)
        require(a["raw"] == b["raw"] == i and b["native_sha256"] == a["files"]["native.png"], "Stale native inputs")
        owner = processed(png(NATIVE_DIR/key/"owner.png",a["files"]["owner.png"],True,NATIVE),True)
        native_rgb = pixels(data["target"][i])
        repaired = pixels(b)
        generated = pixels(data[method][i])
        verify_condition = repaired if method=="surface" else native_rgb
        require(info[method]["inputs"][i]["condition"] == digest(verify_condition), "Unmatched condition")
        require(restore["verified"] and restore["checkpoint"]==MODEL and audit["verified"] and
                b["changed"]>0 and digest(processed(png(NATIVE_DIR/key/"native.png",
                a["files"]["native.png"],size=NATIVE))) == digest(native_rgb), "Invalid 35K evidence")
        require(np.all(owner[:,j-49:j+154]==0), "Unexpected foreground near shaft")
        geom = projection(cal, audit["pole"]["fit"])
        yield i,j,geom,generated,repaired,native_rgb,owner,data[method][i],info[method],b

def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def shadow_attachment(geom, src_x, src_w, generated, image, free):
    # If the contact shadow is actually visible, follow the continuous
    # generated dark component outward from the foot. Limit movement to
    # the near-field end. Do not shift the roadway as a whole.
    x,w,h,z = geom
    u = X-src_x[:,None]
    dark = ((generated.mean(2)<53)&(u>=.48*src_w[:,None])&
            (u<151)&(h[:,None]<-1.03)&free)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(dark.astype("uint8"),8)
    ids = [k for k in range(1,n) if stats[k,4]>130 and stats[k,2]>25 and stats[k,3]>15
           and (u[labels==k].min()<50) and h[np.any(labels==k,axis=1)].min()<-1.56]
    if not ids:
        return image, np.zeros(free.shape,bool)
    shade = np.isin(labels,ids).astype("f")
    distance = cv2.distanceTransform((shade==0).astype("uint8"),cv2.DIST_L2,3)
    gain = soft((-h-1.12)/.70)*soft((h+1.96)/.05)
    delta = (src_x-x)*gain
    src = X+delta[:,None]
    def warp(a):
        return cv2.remap(a,src.astype("f"),np.broadcast_to(YY[:,None],src.shape).astype("f"),cv2.INTER_LINEAR)
    mask = soft((14-np.minimum(warp(distance),distance))/11)*free*soft((src-src_x[:,None]-.5*src_w[:,None]+.8)/2)
    mask *= (gain>0)[:,None]
    return image+(warp(generated).astype(float)-image)*mask[:,:,None],mask>0



def soft(x):
    t = np.clip(x, 0, 1)
    return t*t*(3-2*t)


def smooth(x, std):
    return cv2.GaussianBlur(x[:,None], (1, 0), std).ravel()


def rectify(j, geom, rendered, surface, owner):
    x,w,h,z = geom
    # Estimate the old layer independently from the generated view.
    centre, width = tracks(rendered, j)
    ok = np.isfinite(centre) & (abs(width/w[Y]-1) < .35)
    shift = np.nanmedian(centre[ok]-x[Y][ok])
    ok &= abs(centre-x[Y]-shift)<8
    require(ok.mean()>.67 and abs(shift)<40, "Unreliable ReCam shaft")
    src_x = x+smooth(np.interp(YY,Y[ok],(centre-x[Y])[ok]),5.)
    src_w = w*smooth(np.interp(YY,Y[ok],(width/w[Y])[ok]),9.).clip(.78,1.15)
    # All synthesis confined to union of the source and target footprints.
    # A shared metric cutoff locates the foot between the two crossing frames.
    old = abs(X-src_x[:,None])-.5*src_w[:,None]
    new = abs(X-x[:,None])-.5*w[:,None]
    free = (owner==0) & (h[:,None] > -1.97)
    foot = soft((h+1.927)/.063)[:,None]
    matte = soft((2.05-new)/4.10)*foot*free
    erase = soft((9-old)/6)*soft((h[:,None]+1.965)/.055)*free
    # Match the low-frequency tone on adjacent *background only*. The
    # generated input is preserved bit-exactly outside support.
    clear = ((old>5)&(new>5)&(owner==0)).astype(np.float32)
    blur = lambda a: cv2.GaussianBlur(a,(0,0),12,10)
    d = blur((rendered.astype("f")-surface)*clear[:,:,None])/blur(clear).clip(.04)[:,:,None]
    fill = surface+d.clip(-20,20)
    # Exclude any old native pole colour from the newly exposed
    # background side of the silhouette. Extend from the closest flank.
    u = X-x[:,None]
    flank = np.maximum(abs(u),.5*w[:,None]+4)*np.sign(u)+x[:,None]
    fill = cv2.remap(fill,flank.astype("f"),np.broadcast_to(YY[:,None],flank.shape).astype("f"),cv2.INTER_LINEAR)
    image = rendered+(fill-rendered)*erase[:,:,None]
    image, shadow = shadow_attachment(geom,src_x,src_w,rendered,image,free)
    # Transfer the generated interior only. Avoid dragging background into
    # the new silhouette by clamping at the well-supported shaft core.
    u = (X-x[:,None])/w[:,None]
    src = src_x[:,None]+np.clip(u,-.275,.275)*src_w[:,None]
    pole = cv2.remap(rendered,src.astype("f"),np.broadcast_to(YY[:,None],src.shape).astype("f"),cv2.INTER_LINEAR)
    # Anchor the low frequencies to the mean colour of the supported
    # native core. High-frequency shaft texture remains from this ReCam.
    core = abs(u)<.28
    def mean_rgb(v):
        return (core[:,:,None]*v).sum(1)/core.sum(1)[:,None]
    correction = cv2.GaussianBlur(mean_rgb(surface)-mean_rgb(pole),(1,0),8.)
    pole = pole.astype(float)+.9*correction[:,None,:].clip(-18,22)
    image += (pole-image)*matte[:,:,None]
    result = np.rint(image).clip(0,255).astype("uint8")
    delta = np.any(rendered!=result,axis=2)
    require(not delta[(~free)|((old>9)&(new>3)&~shadow)].any(), "Background spill")
    return result, dict(detected_fraction=rnd(ok.mean()), source_shift_px=rnd(shift), changed=int(delta.sum()),
                       shadow_coverage=int(shadow.sum()), actor_spill=int(delta[owner!=0].sum()), unmasked_spill=int(delta[(old>9)&(new>3)&~shadow].sum()))


def inspect(rgb,j,geom,native_tracks):
    x,w,h,z = geom
    xx,ww = tracks(rgb,j)
    score = morphology((xx,ww))
    ok = np.isfinite(xx)
    valid = np.isfinite(xx+native_tracks[0])
    score["median_axis_error_px"] = rnd(np.nanmedian(abs(xx-x[Y])))
    score["median_35k_error_px"] = rnd(np.nanmedian(abs(xx-native_tracks[0])))
    score["common_rows"] = int(valid.sum())
    score["centre_error_px"] = rnd(score["x_px"]-x[240])
    score["width_error_px"] = rnd(score["width_px"]-w[240])
    # Row-scale edge jitter, paired with edge contrast so that blur alone
    # cannot be mistaken for a quality gain. Missing rows stay missing.
    edges = np.stack([xx-.5*ww,xx+.5*ww])
    score["edge_second_diff_p95_px"] = rnd(np.nanpercentile(abs(np.diff(edges,n=2)),95))
    strip = np.rint(edges[:,ok]).astype(int)[:,:,None]+np.arange(-3,4)
    profiles = rgb[Y[ok,None],strip,0].astype(float)
    score["median_edge_gradient_red"] = rnd(np.median(abs(np.diff(profiles)).max(-1)))
    # Aligned photometry: sample each detected shaft interior at identical
    # physical heights and fractional widths across the compared exposures.
    rows = np.interp(np.linspace(-1.25,1.25,251),h[::-1],YY[::-1])
    require(rows.min()>Y[0] and rows.max()<Y[-1],"No common height support")
    u = np.interp(rows,Y[ok],xx[ok])[:,None]+np.interp(rows,Y[ok],ww[ok])[:,None]*np.linspace(-.2,.2,7)
    patch = cv2.remap(rgb,u.astype("f"),np.broadcast_to(rows[:,None],u.shape).astype("f"),cv2.INTER_LINEAR)
    return score, patch.astype(float)


def evaluate(method):
    rows, previews, temporal = [], [], []
    prev = None
    for i,j,geom,frame,surface,native,owner,source,meta,support in frames(method):
        rect, coverage = rectify(j,geom,frame,surface,owner)
        t = tracks(native,j)
        scores, patches = {}, {}
        for stage, image in (("before",frame),("corrected",rect),("native",native)):
            scores[stage],patches[stage] = inspect(image,j,geom,t)
        if prev:
            d = dict(raw=i)
            for stage, score in scores.items():
                p = prev[0][stage]
                d[stage] = dict(centre_residual_delta_px=rnd(abs(score["centre_error_px"]-p["centre_error_px"])),
                                width_residual_delta_px=rnd(abs(score["width_error_px"]-p["width_error_px"])),
                                aligned_core_mae=rnd(abs(patches[stage]-prev[1][stage]).mean()))
            temporal.append(d)
        prev = scores, patches
        x,w,h,z = geom
        rows.append(dict(raw=i,timestamp_s=i/10,rgb_sha256=digest(rect),input_sha256=source["sha256"],
                         surface_sha256=support["sha256"],projection=dict(x_px=rnd(x[240]),
                         width_px=rnd(w[240]),depth_m=rnd(z[240])),coverage=coverage,scores=scores))
        previews.append((j,frame,rect,native))
    summary = {}
    fields = ("median_axis_error_px","median_35k_error_px","width_spread_px","p95_px","step_px",
              "kink_px","edge_second_diff_p95_px","median_edge_gradient_red","coverage")
    for stage in scores:
        values = [r["scores"][stage] for r in rows]
        summary[stage] = dict(
            frame_means={k:rnd(np.mean([r[k] for r in values])) for k in fields},
            worst={k:max(r[k] for r in values) for k in ("gap_px","step_px","kink_px","median_axis_error_px")},
            temporal_means={k:rnd(np.mean([r[stage][k] for r in temporal])) for k in temporal[0][stage]})
    notes = [
        "Six-frame CPU geometry diagnostic only. No new ReCam samples. No full-clip integration.",
        "The 2.05 px half transition was chosen from control for matching median red-edge contrast.",
        "The common foot limit is -1.895 m relative to the fitted centre, from the native crossing in control.",
        "One shaft fit from lateral_surface01. Source texture from same generated frame with native low-frequency tone.",
        "Disocclusions use shifted 35K support. No measured RGB read for correction.",
        "The shadow adjustment connects the near end only. Background detail and true shifted-view colour are unverified.",
        "Height-aligned core MAE uses 251 heights over +/-1.25m, 7 interior samples and interpolated missing row detections.",
        "Ridge detections can be biased by the cabinet and crossing wires. No temporal checks across 053/054 or 059/060."]
    return dict(case=CASE,camera=CAM,checkpoint=MODEL,method="pole_"+method,frames=len(rows),fps=10,
                verified=True,source=meta,surface_manifest_sha256=MANIFEST,
                surface_dir=str(SURFACE),artifact_kind="postprocessed_diagnostic",gpu_updates=0,notes=notes,rows=rows,
                summary=summary,temporal=temporal),previews


def publish(method):
    out = HERE/"lateral_pole01"/method
    require(out.resolve()==out and not out.exists() and not out.is_symlink(),"Use a fresh directory")
    report,previews = evaluate(method)
    out.mkdir(parents=True)
    report["code_sha256"] = {name:sha(HERE/name) for name in
                             ("lateral_pole.py","lateral_assess.py","lateral_eval.py","tri_observation.py","tri_audit.py")}
    tiles = []
    for r,(j,frame,rect,native) in zip(report["rows"],previews):
        path = out/f'raw{r["raw"]:03d}.png'
        with path.open("xb") as f:
            Image.fromarray(rect).save(f,"PNG")
        r.update(path=str(path),sha256=sha(path))
        require(np.array_equal(pixels(r),rect),"Saved RGB mismatch")
        tile = np.zeros((507,318,3),"uint8")
        for k,img,name in ((0,frame,method),(1,rect,"corrected"),(2,native,"35K")):
            a = k*106
            tile[25:505,a:a+104] = img[:,j-52:j+52]
            cv2.putText(tile,f'{r["raw"]:03d} '+name,(a+3,16),cv2.FONT_HERSHEY_SIMPLEX,.4,
                        (190,235,224),1,cv2.LINE_AA)
        tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])])
    preview = out/"preview.jpg"
    with preview.open("xb") as f:
        Image.fromarray(sheet).save(f,"JPEG",quality=95,subsampling=0)
    report["preview"] = dict(path=str(preview),sha256=sha(preview))
    manifest = out/"complete.json"
    with manifest.open("x") as f:
        json.dump(report,f,sort_keys=True,allow_nan=False,indent=2)
    print(json.dumps(dict(path=str(manifest),sha256=sha(manifest),summary=report["summary"],
                          preview=sha(preview),raw058=report["rows"][4]["sha256"])))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method",choices=("control","actual","surface"),required=True)
    publish(p.parse_args().method)
