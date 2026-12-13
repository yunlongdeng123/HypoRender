"""Offline A7 comparison using only already-computed static C anchors.

python -Bu single/transfer.py single/r1 single/r1/qprobe single/r1/outputs/a7_delete/candidate/front
Optional --extra PROBE2 PROBE3 adds verified anchors. No model calls, geometry
changes, or future information are used for the physical actor roster.
"""
import argparse
import bisect
from pathlib import Path
import time

import cv2
import numpy as np

import road_c as c
from gpu_sequence import ROAD
from road_patch import _gray, _smooth
from road_c import q, key, read, require, save, sha, rgb8


def ground(K, T, road, x, y):
    """Intersect pixel-centre rays with the fitted map height, never with floaters.

    Off-grid rays use constant extension of the nearest map boundary. Report
    these separately: the 24 x 16 m road tile does not reach the horizon.
    """
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(K).T @ T[:3,:3].T
    dz = rays[...,2]
    dz = np.where(dz < -.004, dz, 1.)
    h = road["height"]
    z = float(np.median(h))
    for _ in range(6):
        depth = (z-T[2,3])/dz
        xy = T[:2,3] + rays[...,:2]*depth[...,None]
        uv = ((xy-road["origin"])/road["step"]).astype("f")
        z = cv2.remap(h, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    direct = ((uv[...,0] >= 0) & (uv[...,0] < h.shape[1]-1) &
              (uv[...,1] >= 0) & (uv[...,1] < h.shape[0]-1))
    valid = ((dz < 0) & (depth > 2.) & (depth < 130.) &
             (abs(depth*dz+T[2,3]-z) < .025))
    return np.dstack((xy, depth*dz+T[2,3])), valid, direct


def project(world, K, T):
    camera = (world-T[:3,3]) @ T[:3,:3]
    uvz = camera @ K.T
    uv = (uvz[...,:2]/np.maximum(uvz[...,2:], .001)).astype("f")
    valid = ((camera[...,2] > 0) & (uv[...,0] >= 0) & (uv[...,0] <= 479)
             & (uv[...,1] >= 0) & (uv[...,1] <= 319))
    return uv, valid


def warp(image, uv):
    return cv2.remap(image, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def neighbors(raw, keys):
    i = bisect.bisect_left(keys, raw)
    if i == len(keys) or keys[i] == raw or i == 0:
        return [(keys[min(i, len(keys)-1)], 1.)]
    a, b = keys[i-1], keys[i]
    t = float(_smooth((raw-a)/(b-a)))
    return [(a, 1.-t), (b, t)]


def load_anchors(paths, folder, rows):
    anchors, evidence = {}, []
    for path in paths:
        doc = c.finish(path, False)
        require(doc["camera"] == "front", "Only the original front sensor is supported")
        jobs = read(path/"manifest.json")["jobs"]
        evidence.append(dict(path=str(path), complete_sha256=sha(path/"complete.json"),
                        raw=[j["raw"] for j in jobs], calls=doc["calls"], reused=doc["reused"]))
        origin = Path(read(path/"prepared.json")["source"])
        for job in jobs:
            i = job["raw"]
            row, name = rows[i], key(i)
            other = read(origin/name/"receipt.json")
            require(row["source"]["8"]["n"] and all(row[k] == other[k] for k in
                    ("exposure", "camera", "K", "rgb", "base", "edit", "source", "target"))
                    and row["files"]["static.png"] == other["files"]["static.png"],
                    "Foreign anchor at "+name)
            digest = doc["predictions"][name]["png_sha256"]
            if i in anchors:
                require(anchors[i]["prediction_sha256"] == digest, "Conflicting anchor "+name)
                continue
            static = q.rgb(folder/name/"static.png").astype("f")
            delta = c.aligned_delta(q.rgb(path/job["output"]), q.rgb(path/job["primary"]))
            # Keep the static source free of all rendered dynamic colours.
            # In particular neither the Qwen whole-scene composite nor the
            # original A7 RGB is a texture donor.
            clean = np.clip(static + 255.*delta, 0., 255.)
            anchors[i] = dict(K=np.asarray(row["K"]), T=np.asarray(row["camera"]),
                              clean=clean, prediction_sha256=digest)
    require(anchors, "No completed A7 static C prediction")
    return anchors, evidence


def proposal(world, pairs, anchors):
    """Interpolate in map correspondence. Do not attenuate for a missing neighbour."""
    accum = np.zeros(world.shape, "f")
    mass = np.zeros(world.shape[:2], "f")
    for i, temporal in pairs:
        a = anchors[i]
        uv, ok = project(world, a["K"], a["T"])
        clean = warp(a["clean"], uv)
        luma = _gray(clean)
        # Reject implausible colour, dark replicas and bright hallucinations.
        # Real lane paint is protected separately in the target view.
        plausible = (_smooth((luma-32.)/21.) * _smooth((176.-luma)/28.)
                     * _smooth((58.-np.ptp(clean, axis=2))/21.))
        weight = (ok*temporal*plausible).astype("f")
        accum += clean*weight[...,None]
        mass += weight
    donor = accum/np.maximum(1.e-6, mass[...,None])
    # Fill only small holes within a few pixels of valid projected Qwen donors.
    norm = cv2.GaussianBlur(mass, (11,11), 2.)
    smooth = cv2.GaussianBlur(accum, (11,11), 2.)/np.maximum(1.e-6, norm[...,None])
    blend = _smooth(mass/.55)
    donor = smooth+(donor-smooth)*blend[...,None]
    confidence = _smooth(np.maximum(mass,norm)/.38)
    return donor, confidence


def window(was):
    y, x = np.where(was)
    # Ignore isolated owner specks when estimating the scale of the penumbra.
    lo, hi = np.percentile(np.column_stack((x,y)), [.5,99.5], axis=0)
    scale = float(np.clip(max(hi-lo)+1, 12., 175.))
    r = int(np.ceil(.27*scale+9))
    roi = np.s_[max(0,int(lo[1])-r):min(was.shape[0],int(hi[1])+r+1),
                max(0,int(lo[0])-r):min(was.shape[1],int(hi[0])+r+1)]
    return roi, scale, float(lo[1]+.36*(hi[1]-lo[1]))


def support(was, safe, y, lower, scale, native, donor, confidence):
    """A7 silhouette and connected lower residuals, excluding live surfaces."""
    dist = cv2.distanceTransform((~was).astype("uint8"), cv2.DIST_L2, 5)
    lum = _gray(native)
    # Fit a bounded exposure bias using the intact asphalt just outside A7.
    radius = max(5., scale*.26)
    rim = (safe & (dist > radius*.45) & (dist <= radius+5) & (y > lower)
           & (np.max(abs(native-donor), axis=-1) < 19.) & (confidence > .7)
           & (lum > 48.) & (lum < 130.) & (np.ptp(native, axis=-1) < 35.))
    bias = np.zeros(3, "f")
    if rim.sum() >= 36:
        bias = np.median(native[rim]-donor[rim], axis=0).clip(-9., 9.)
    donor = donor+bias
    expected = _gray(donor)
    lift = expected-lum
    # Preserve lane paint in the native view. Dynamically exposed surfaces
    # have already been excluded by owner and float visible mass.
    paint = (lum > 135.) & (np.ptp(native, axis=2) < 42.)
    safe = safe & (confidence > 0) & ~paint
    dark = (lift > 8.) & (lum < 81.)
    tinted = (np.ptp(native-donor, axis=-1) > 15.) & (lum < 113.)
    shoulder = (dist <= radius) & (y > lower) & (dark | tinted)
    core = was & safe
    _, labels = cv2.connectedComponents((safe & (was | shoulder)).astype("uint8"))
    joined = np.isin(labels,np.unique(labels[core])) & (labels > 0)
    # Correct the body completely. Use a small soft transition beyond its edge
    # and a scale-aware taper for the connected dark shoulder.
    body = _smooth(1.-dist/max(2., .041*scale))
    shadow = joined * _smooth((radius-dist)/max(2.,radius*.32))
    shadow *= np.maximum(_smooth((lift-6.)/14.), _smooth((np.ptp(native-donor, axis=2)-9.)/18.))
    weight = np.maximum(body, shadow)*safe
    filtered = cv2.GaussianBlur(weight.astype("f"), (5,5), .9)
    weight = (np.maximum(weight, filtered)*safe*confidence).astype("f")
    return donor, weight, bias


def temporal(previous, world, valid, native, output):
    stats = dict(overlap=0, native_mae=None, candidate_mae=None, candidate_p95=None)
    if previous is None:
        return stats
    uv, ok = project(world, previous["K"], previous["T"])
    use = valid & ok & (warp(previous["weight"], uv) > .5)
    stats["overlap"] = int(use.sum())
    if use.any():
        for name, image in (("native", native), ("candidate", output)):
            delta = abs(warp(previous[name].astype("f"), uv)[use]-image[use]).mean(1)
            stats[name+"_mae"] = float(delta.mean())
            if name == "candidate":
                stats["candidate_p95"] = float(np.percentile(delta,95))
    return stats


def transfer(row, native, was, owner, layers, static, road, anchors, previous):
    raw = row["raw"]
    K, T = np.asarray(row["K"]), np.asarray(row["camera"])
    result = native.copy()
    weight = np.zeros(owner.shape, "f")
    stats = dict(anchors=[], source_pixels=row["source"]["8"]["n"], owner_pixels=int(was.sum()),
                 route="native_no_dominant_a7", outside_support_changes=0, protected_changes=0,
                 changed_pixels=0, shoulder_changes=0, extrapolated_changes=0, support_pixels=0,
                 core_pixels=0, core_uncovered=0, native_dark=0, candidate_dark=0,
                 temporal=dict(overlap=0, native_mae=None, candidate_mae=None, candidate_p95=None))
    if layers is not None:
        require(was.any(), "A7 source mask absent")
        roi, scale, lower = window(was)
        y, x = np.mgrid[roi]
        pairs = neighbors(raw, sorted(anchors))
        world, valid, direct = ground(K, T, road, x, y)
        color, confidence = proposal(world, pairs, anchors)
        w = layers["static_visible"]
        protected = (owner != 0) | (layers["alpha"]-w > .01)
        safe = valid & ~protected[roi] & (w[roi] > 0)
        donor, weight[roi], bias = support(was[roi], safe, y, lower, scale,
                                           native[roi].astype("f"), color, confidence)
        # Transfer only the target's independent static residual under its own
        # joint W/alpha. Keep all other premultiplied contributions unchanged.
        local = {k:layers[k][roi] for k in ("rgb_linear","static_alpha","static_visible")}
        residual = (donor-static[roi].astype("f"))/255.
        joint, _ = c.visible_transfer(local, residual * weight[roi][...,None])
        require(np.isfinite(joint).all(), "Nonfinite composite")
        result[roi] = rgb8(joint)
        changed = np.any(result != native, axis=2)
        core = safe & was[roi]
        old_dark, new_dark = _gray(native[roi]) < 40., _gray(result[roi]) < 40.
        stats.update(anchors=[dict(raw=i, weight=t) for i,t in pairs],
            route="anchor" if raw in anchors else "reprojected", exposure_bias=bias.tolist(),
            protected_changes=int((changed & protected).sum()), changed_pixels=int(changed.sum()),
            support_pixels=int((weight > 0).sum()), shoulder_changes=int((changed & ~was).sum()),
            outside_support_changes=int((changed & (weight == 0)).sum()),
            extrapolated_changes=int((changed[roi] & ~direct).sum()),
            core_pixels=int(core.sum()), core_uncovered=int((core & (weight[roi] == 0)).sum()),
            native_dark=int((core & old_dark).sum()), candidate_dark=int((core & new_dark).sum()),
            temporal=temporal(previous,world,weight[roi] > .5,native[roi],result[roi]))
        require(not stats["protected_changes"] and not stats["outside_support_changes"],
                "Protected pixels changed")
    return dict(K=K, T=T, native=native, candidate=result, weight=weight), stats


def summarize(rows):
    summary = {k:sum(r[k] for r in rows) for k in (
        "source_pixels","core_pixels","core_uncovered","changed_pixels","shoulder_changes",
        "support_pixels","outside_support_changes","protected_changes",
        "extrapolated_changes","native_dark","candidate_dark")}
    samples = [r for r in rows if r["temporal"]["overlap"] > 0]
    n = sum(r["temporal"]["overlap"] for r in samples)
    summary["temporal"] = dict(pairs=len(samples), overlap=n)
    for field in ("native_mae","candidate_mae"):
        summary["temporal"][field] = (sum(r["temporal"][field]*r["temporal"]["overlap"]
                                        for r in samples)/n if n else None)
    summary["largest_candidate_mae_raw"] = [r["raw"] for r in sorted(samples,
        key=lambda r:r["temporal"]["candidate_mae"], reverse=True)[:5]]
    return summary


def build(run, probes, out):
    start = time.monotonic()
    road_path = c.HERE.parent/"road.npz"
    require(sha(road_path) == ROAD, "Unexpected road tile")
    with np.load(road_path,allow_pickle=False) as archive:
        road = {k:archive[k] for k in ("height","origin","step")}
    road["height"] = road["height"].astype("f")
    folder = run/"native/a7_delete/front"
    camera, rows = c.source(folder, None)
    require(camera == "front" and len(rows) == 199, "Expected all front exposures")
    anchors, sources = load_anchors(probes, folder, rows)
    binding = dict(case="a7_delete",method="candidate",camera=camera,checkpoint=q.SHA,
             native_sha256=sha(folder/"complete.json"),road_sha256=ROAD, probes=sources,
             code={p.name:sha(p) for p in (Path(__file__),c.HERE/"road_c.py",q.HERE/"qwen_surface.py",
                                          c.HERE.parent/"road_patch.py")})
    if (out/"binding.json").is_file():
        require(read(out/"binding.json") == binding, "Use a fresh output for new anchors")
    else:
        out.mkdir(parents=True,exist_ok=False)
        save(out/"binding.json",binding)
    previous, reports = None, []
    for row in rows:
        raw = row["raw"]
        entry = folder/key(raw)
        native, was, owner, layers = c.arrays(entry,row)
        static = q.rgb(entry/"static.png") if layers is not None else None
        previous, stats = transfer(row,native,was,owner,layers,static,road,anchors,previous)
        path, mask = [out/k/(key(raw)+".png") for k in ("frames","support")]
        # Nonzero saved support is exactly the set of nonzero float weights.
        alpha = np.ceil(previous["weight"].clip(0,1)*255).astype("uint8")
        for p, image, mode in ((path,previous["candidate"],"RGB"),(mask,alpha,"L")):
            if not p.exists():
                q.png(p,image)
            require(np.array_equal(c.pixels(p,mode),image), "Unexpected output "+str(p))
        reports.append(dict(raw=raw,path=str(path),sha256=sha(path),
            rgb_sha256=q.pixel_sha(previous["candidate"]),support=str(mask),support_sha256=sha(mask),**stats))
        if raw in anchors or raw%20 == 0:
            print("A7_TRANSFER",raw,stats["changed_pixels"],"dark",stats["native_dark"],
                  stats["candidate_dark"],"temporal",stats["temporal"],flush=True)
    summary = summarize(reports)
    doc = dict(binding, rows=reports, summary=summary, anchor_raws=sorted(anchors),
               anchor_predictions=len(anchors), new_qwen_calls=0, training_updates=0,
               frame_count=len(rows), human_verdict=None, offline=True,
               appearance="Existing fixed-reference static C predictions at anchor_raws only",
               transfer="Two-sided temporal blend on measured tile with border-height extension",
               support="A7 source dominant mask and connected penumbra, target static only",
               temporal_metric="RGB MAE after current-to-previous ground warp, both weights >0.5")
    if not (out/"complete.json").exists():
        save(out/"complete.json",doc)
    require(read(out/"complete.json") == doc, "Conflicting completion")
    print("A7_TRANSFER_VERIFIED",len(reports),summary,"seconds",time.monotonic()-start,flush=True)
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
