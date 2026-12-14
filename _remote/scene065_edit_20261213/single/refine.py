"""A7 static C refinement with continuous visibility and a soft road boundary.

python -Bu single/refine.py single/r1 single/r1/qprobe NEW_OUT [--extra PROBE ...]
The previous transfer is recomputed on the same anchors for matched diagnostics.
No inference, changes to scene geometry, actor visibility, or alpha.
"""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np

import transfer as t
from transfer import _gray, _smooth, c, key, q, read, require, rgb8, save, sha


def gaussian(a, sigma):
    return cv2.GaussianBlur(a.astype("f"), (0,0), sigma)


def project_clean(world, pairs, anchors):
    """Keep lane paint intact, including at moving anchor boundaries."""
    total = np.zeros_like(world,dtype="f")
    mass = np.zeros(world.shape[:2],"f")
    for raw, fraction in pairs:
        a = anchors[raw]
        uv, ok = t.project(world,a["K"],a["T"])
        confidence = ok*fraction
        total += t.warp(a["clean"],uv)*confidence[...,None]
        mass += confidence
    return total/np.maximum(mass[...,None],1.e-6), mass


def texture(clean, projection):
    """Suppress Qwen asphalt grain while retaining markings and far edges."""
    good = (projection > 0).astype("f")
    soft = gaussian(clean*good[...,None],1.05)/np.maximum(1.e-6,gaussian(good,1.05))[...,None]
    y = _gray(clean)
    edge = np.maximum(_smooth((y-108.)/42.), _smooth((abs(y-_gray(soft))-10.)/23.))
    detail = .12+.76*edge
    return soft+(clean-soft)*detail[...,None]


def field(was, static, clean, owner, scale, y, lower, projection):
    """Estimate road colour from intact asphalt and grow connected shadow support."""
    dist = cv2.distanceTransform((~was).astype("uint8"),cv2.DIST_L2,5)
    radius = max(5.,.29*scale)
    base = static.astype("f")
    gray = _gray(base)
    filtered = texture(clean, projection)
    pred = _gray(filtered)
    # Leave the old vehicle and its contact penumbra out of the reference rim.
    # A smooth, low-frequency per-channel offset matches the current exposure.
    use = ((owner == 0) & (projection > .95) & (dist > max(4.,.07*scale))
           & (dist <= radius+9.) & (y > lower) & (gray > 48.) & (gray < 125.)
           & (pred > 54.) & (pred < 125.) & (np.ptp(base,axis=-1) < 32.)
           & (np.max(abs(base-filtered),axis=-1) < 30.))
    offset = base-filtered
    bias = np.zeros(3,"f")
    if use.sum() >= 24:
        bias = np.median(offset[use],axis=0).clip(-16.,16.)*min(1.,use.sum()/64.)
    sigma = max(6.,scale*.15)
    rim = gaussian(use,sigma)
    local = gaussian(offset*use[...,None],sigma)
    matched = (local + .025*bias)/(rim+.025)[...,None]
    # Preserve the brightness of white lane paint through the blend.
    road = filtered + matched.clip(-19.,19.)*(1.-.8*_smooth((pred-115.)/48.))[...,None]

    # Any bright paint within the old body must receive the whole Qwen
    # correction. Do not stencil the road according to individual pixel colour.
    anomaly = (((_gray(road)-gray > 7.) & (gray < 80.)) |
               ((np.ptp(base-road,axis=-1) > 13.) & (gray < 111.)))
    tentative = (dist < radius) & (y > lower) & anomaly
    _, components = cv2.connectedComponents((tentative | was).astype("uint8"))
    linked = np.isin(components,np.unique(components[was])) & (components > 0)
    shoulder = cv2.distanceTransform((~linked).astype("uint8"),cv2.DIST_L2,5)
    falloff = max(5.,scale*.16)
    wide = _smooth(1.-np.maximum(0.,shoulder-1.)/falloff)
    near = _smooth((radius+5.-dist)/max(.31*radius,4.))
    # Weights depend on low-frequency road support, never hard dynamic masks.
    weight = np.minimum(wide,near)
    weight = gaussian(weight,max(.8,.019*scale))
    weight = np.maximum(weight,_smooth((3.-dist)/2.))
    weight = (weight*projection).clip(0.,1.).astype("f")
    return np.clip(road,0.,255.),weight,bias


def diagnostics(old, new, was, safe, old_w, new_w):
    """Measure both outputs on identical contours and a common road region."""
    region = (was | (old_w > .5) | (new_w > .5)) & safe
    # Pool finite differences across both the previous and the proposed
    # half-weight contours. Exclude dynamic silhouette edges for both images.
    edges = []
    for axis in (0,1):
        both = np.diff((old_w > .5),axis=axis) | np.diff((new_w > .5),axis=axis)
        roads = (safe[1:] & safe[:-1]) if axis == 0 else (safe[:,1:] & safe[:,:-1])
        edges.append(both & roads)
    result = dict(contour_pairs=sum(int(a.sum()) for a in edges),road_pixels=int(region.sum()))
    for name, image in (("before",old),("after",new)):
        lum = _gray(image.astype("f"))
        gradient = np.concatenate([np.abs(np.diff(lum,axis=i)[mask]) for i,mask in enumerate(edges)])
        isolated = (cv2.medianBlur(lum,5)-lum > 18.) & (lum < 65.)
        result[name] = dict(contour_mae=float(gradient.mean()) if gradient.size else None,
            contour_p95=float(np.percentile(gradient,95)) if gradient.size else None,
            jumps_over_20=int((gradient > 20.).sum()), dark_below_40=int((region & (lum < 40.)).sum()),
            dark_impulses=int((isolated & region).sum()))
    return result


def refine(row, native, was, owner, layers, static, road, anchors, previous):
    prior, old = t.transfer(row,native,was,owner,layers,static,road,anchors,None)
    result = dict(K=prior["K"],T=prior["T"],native=native,candidate=native.copy(),
                  weight=np.zeros(owner.shape,"f"))
    raw = row["raw"]
    if layers is None:
        old.update(mixed_dynamic_changes=0,nonstatic_owner_changes=0,
                   opaque_changes=0, nonstatic_max_error=0., matched=None)
        return result,old,None
    roi, scale, lower = t.window(was)
    y,x = np.mgrid[roi]
    pairs = t.neighbors(raw, sorted(anchors))
    world,valid,direct = t.ground(result["K"],result["T"],road,x,y)
    clean, mass = project_clean(world,pairs,anchors)
    distance = cv2.distanceTransform((valid & (mass > 0)).astype("uint8"),cv2.DIST_L2,5)
    projection = _smooth(distance/max(2.,scale*.036))*_smooth(mass/.50)
    color, weight, bias = field(was[roi],static[roi],clean,owner[roi],scale,y,lower,projection)
    w = layers["static_visible"]
    dynamic = layers["alpha"]-w
    opaque = (w <= 0) | (dynamic >= .995)
    weight[opaque[roi]] = 0.
    result["weight"][roi] = weight
    # Keep original dynamic and sky contributions. The static fraction can be
    # nonzero behind another car, so a dominant-owner stencil creates holes.
    local = {k:layers[k][roi] for k in ("rgb_linear","static_alpha","static_visible")}
    residual = (color-static[roi].astype("f"))/255.*weight[...,None]
    joint, correction = c.visible_transfer(local,residual)
    error = float(np.max(abs((joint-correction)-local["rgb_linear"])))
    require(np.isfinite(joint).all() and error < 1e-6,"Residual decomposition failed")
    result["candidate"][roi] = rgb8(joint)
    changed = np.any(result["candidate"] != native,axis=2)
    mixed = (owner != 0) | (dynamic > .01)
    core = valid & was[roi] & ~mixed[roi] & (w[roi] > 0)
    comparison = diagnostics(prior["candidate"][roi],result["candidate"][roi],was[roi],
                    valid & (owner[roi] == 0) & (dynamic[roi] <= .20) & (w[roi] > 0),
                    prior["weight"][roi],weight)
    # Common ground support for all three temporal comparisons. Require both
    # methods' support in both frames. Current camera and warp are identical.
    common = np.minimum(result["weight"],prior["weight"])
    for label, current in (("before",prior),("after",result)):
        comparison[label]["temporal"] = t.temporal(previous[label] if previous else None,
                        world,common[roi]>.5,native[roi],current["candidate"][roi])
    require(comparison["before"]["temporal"]["overlap"] == comparison["after"]["temporal"]["overlap"],
            "Unmatched temporal masks")
    memory = dict(before=dict(prior,weight=common),after=dict(result,weight=common),current=result)
    stats = dict(anchors=old["anchors"], source_pixels=old["source_pixels"], owner_pixels=old["owner_pixels"],
        route=old["route"],exposure_bias=bias.tolist(),support_pixels=int((weight>0).sum()),
        core_pixels=int(core.sum()),core_uncovered=int((core & (weight == 0)).sum()),
        changed_pixels=int(changed.sum()),shoulder_changes=int((changed & ~was).sum()),
        protected_changes=int((changed & opaque).sum()),opaque_changes=int((changed & opaque).sum()),
        mixed_dynamic_changes=int((changed & mixed).sum()),
        nonstatic_owner_changes=int((changed & (owner != 0)).sum()),nonstatic_max_error=error,
        outside_support_changes=int((changed & (result["weight"] == 0)).sum()),
        extrapolated_changes=int((changed[roi] & ~direct).sum()),
        native_dark=int((core & (_gray(native[roi]) < 40)).sum()),
        candidate_dark=int((core & (_gray(result["candidate"][roi]) < 40)).sum()),
        temporal=t.temporal(previous["current"] if previous else None,world,
                            weight>.5,native[roi],result["candidate"][roi]),matched=comparison)
    require(not stats["protected_changes"] and not stats["outside_support_changes"],
            "Changed an opaque surface or left the support")
    return result,stats,memory


def summarize(rows):
    stats = t.summarize(rows)
    for k in ("mixed_dynamic_changes","nonstatic_owner_changes","opaque_changes"):
        stats[k] = sum(r[k] for r in rows)
    stats["nonstatic_max_error"] = max(r["nonstatic_max_error"] for r in rows)
    matched = [r["matched"] for r in rows if r["matched"] is not None]
    count = sum(r["contour_pairs"] for r in matched)
    area = sum(r["road_pixels"] for r in matched)
    summary = dict(contour_pairs=count,road_pixels=area)
    for label in ("before","after"):
        frames = [r[label] for r in matched]
        temp = [r["temporal"] for r in frames if r["temporal"]["overlap"]]
        n = sum(r["overlap"] for r in temp)
        summary[label] = dict(contour_mae=sum((r[label]["contour_mae"] or 0.)*r["contour_pairs"]
                   for r in matched)/count if count else None,
            dark_below_40=sum(f["dark_below_40"] for f in frames),
            dark_impulses=sum(f["dark_impulses"] for f in frames),
            jumps_over_20=sum(f["jumps_over_20"] for f in frames),
            temporal_overlap=n,temporal_frames=len(temp),
            temporal_mae=sum(r["candidate_mae"]*r["overlap"] for r in temp)/n if n else None)
    stats["matched"] = summary
    return stats


def build(run,probes,out):
    start = time.monotonic()
    path = c.HERE.parent/"road.npz"
    require(sha(path) == t.ROAD, "Unexpected measured road tile")
    with np.load(path,allow_pickle=False) as f:
        road = {k:f[k] for k in ("height","origin","step")}
    road["height"] = road["height"].astype("f")
    folder = run/"native/a7_delete/front"
    camera,rows = c.source(folder,None)
    require(camera == "front" and len(rows)==199,"Expected full front sequence")
    anchors, sources = t.load_anchors(probes,folder,rows)
    binding = dict(case="a7_delete",method="candidate",camera=camera,checkpoint=q.SHA,
        variant="continuous_static_residual",native_sha256=sha(folder/"complete.json"),
        road_sha256=t.ROAD,probes=sources,code={p.name:sha(p) for p in (
            Path(__file__),Path(t.__file__),Path(c.__file__),q.HERE/"qwen_surface.py",
            c.HERE.parent/"road_patch.py")})
    if (out/"binding.json").exists():
        require(read(out/"binding.json") == binding,"Use a fresh output for the revised method")
    else:
        out.mkdir(parents=True,exist_ok=False)
        save(out/"binding.json",binding)
    reports,previous = [],None
    for row in rows:
        raw = row["raw"]
        entry = folder/key(raw)
        native,was,owner,layers = c.arrays(entry,row)
        static = q.rgb(entry/"static.png") if layers is not None else None
        current,stats,previous = refine(row,native,was,owner,layers,static,road,anchors,previous)
        target,mask = [out/k/(key(raw)+".png") for k in ("frames","support")]
        alpha = np.ceil(current["weight"].clip(0,1)*255).astype("uint8")
        for p,image,mode in ((target,current["candidate"],"RGB"),(mask,alpha,"L")):
            if not p.exists():
                q.png(p,image)
            require(np.array_equal(c.pixels(p,mode),image),"Unexpected output "+str(p))
        reports.append(dict(raw=raw,path=str(target),sha256=sha(target),rgb_sha256=q.pixel_sha(current["candidate"]),
                            support=str(mask),support_sha256=sha(mask),**stats))
        if raw in anchors or raw%20==0:
            print("A7_REFINED",raw,stats["changed_pixels"],stats["matched"],flush=True)
    summary = summarize(reports)
    doc = dict(binding,rows=reports,summary=summary,anchor_raws=sorted(anchors),
        anchor_predictions=len(anchors),new_qwen_calls=0,training_updates=0,
        frame_count=len(reports),human_verdict=None,offline=True,
        appearance="Front fixed-reference static C at anchor_raws only, no new inference",
        transfer="Measured ground with edge-height extension and neighbouring camera reprojection",
        support="A7 and linked penumbra with feathered, exposure-matched static W/alpha residual",
        protected_rule="W=0 or dynamic visible mass >=0.995. Mixed pixels retain original dynamic contributions.",
        comparison="Same anchors, before=transfer.py. Contours pool both half-weight boundaries on mostly static road.",
        temporal_metric="RGB MAE across adjacent ground projections. Matched overlap requires both weights >0.5.")
    if not (out/"complete.json").exists():
        save(out/"complete.json",doc)
    require(read(out/"complete.json") == doc,"Conflicting completion")
    print("A7_REFINED_VERIFIED",summary,"seconds",time.monotonic()-start,flush=True)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("probe",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--extra",nargs="+",type=Path,default=[])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    build(args.root.resolve(),[p.resolve() for p in [args.probe]+args.extra],args.out.resolve())
