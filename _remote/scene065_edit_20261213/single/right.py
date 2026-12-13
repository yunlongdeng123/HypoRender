"""Restricted cross-camera A7 candidate. No Qwen inference on the right sensor.

python -Bu single/right.py single/r1 single/r1/qprobe single/r1/outputs/a7_delete/candidate/front_right
Optional --extra PROBE2 PROBE3 supplies more completed front-camera anchors.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import transfer as t
from transfer import c, key, q, read, require, save, sha, rgb8, _gray, _smooth


def clock_pairs(exposure, anchors):
    times = {a["exposure"]:raw for raw,a in anchors.items()}
    require(len(times) == len(anchors), "Duplicate donor exposure")
    return [(times[time], w) for time,w in t.neighbors(exposure, sorted(times))]


def static_pixels(owner, layers):
    w = layers["static_visible"]
    return (owner == 0) & (layers["alpha"]-w <= .01) & (w > .50)


def front_anchors(probes, folder):
    camera, rows = c.source(folder, None)
    require(camera == "front" and len(rows) == 199, "Expected front source")
    anchors, sources = t.load_anchors(probes, folder, rows)
    for raw, a in anchors.items():
        row = rows[raw]
        _, _, owner, layers = c.arrays(folder/key(raw), row)
        a.update(exposure=row["exposure"], safe=static_pixels(owner, layers).astype("f"))
    return anchors, sources


def cross_project(world, pairs, anchors):
    rgb = np.zeros_like(world,dtype="f")
    mass = np.zeros(world.shape[:2], "f")
    projected = np.zeros(mass.shape,bool)
    visible = np.zeros_like(projected)
    both = np.zeros(mass.shape,"uint8")
    for raw, wt in pairs:
        a = anchors[raw]
        uv, ok = t.project(world, a["K"], a["T"])
        # All bilinear taps contributing to a donor must be unoccluded. Never
        # extend a border pixel or blur an in-frame value over a coverage gap.
        seen = ok & (t.warp(a["safe"],uv) >= .99999)
        projected |= ok
        visible |= seen
        color = t.warp(a["clean"],uv)
        gray = _gray(color)
        confidence = (_smooth((gray-35.)/18.) * _smooth((160.-gray)/25.)
                      * _smooth((53.-np.ptp(color,axis=-1))/20.))
        weight = (wt * seen * confidence).astype("f")
        rgb += weight[...,None]*color
        mass += weight
        both += (weight > 0)
    return rgb/np.maximum(mass[...,None],1e-6), _smooth(mass/.45), projected, visible, both == 2


COUNTS = ("native_changed", "owner_pixels", "changed_owner_pixels", "target_safe", "in_road_tile",
          "front_projected", "front_visible", "front_plausible", "two_donors", "outside_projection_changes",
          "unchanged_input_edits", "outside_a7_changes")


def repair(row, base, native, was, owner, layers, static, road, anchors, previous):
    # In the right camera A7 is often just a sliver at the left image edge.
    # A change in a tiny subdominant Gaussian is not proof of a recoverable patch.
    changed = np.any(base != native, axis=-1)
    seed = changed & was
    require(int(changed.sum()) == row["changed"], "Wrong base or target")
    result, stats = t.transfer(row, native, was, owner, None, None, road, {}, previous)
    stats.update({k:0 for k in COUNTS})
    stats.update(native_changed=int(changed.sum()), owner_pixels=int(was.sum()),
                 changed_owner_pixels=int(seed.sum()))
    if not changed.any() or layers is None or not seed.any():
        stats["route"] = ("native_unchanged" if not changed.any() else
                          "native_no_dominant_a7" if layers is None else "native_no_changed_a7_mask")
        return result,stats
    roi, scale, lower = t.window(seed)
    y,x = np.mgrid[roi]
    K, T = result["K"], result["T"]
    world, valid, measured = t.ground(K,T,road,x,y)
    pairs = clock_pairs(row["exposure"],anchors)
    donor, confidence, projected, seen, two = cross_project(world,pairs,anchors)
    static_ok = static_pixels(owner,layers)
    core = seed[roi] & static_ok[roi]
    ground = core & valid & measured
    observed = ground & seen
    # Cross-camera edits are stricter than the front-only candidate. Require
    # both A7 ownership and an actual deletion effect at every modified pixel.
    safe = static_ok[roi] & valid & measured & seen
    donor, weight, bias = t.support(seed[roi],safe,y,lower,scale,native[roi].astype("f"),
                                    donor,confidence)
    weight *= core
    local = {k:layers[k][roi] for k in ("rgb_linear","static_alpha","static_visible")}
    residual = (donor-static[roi].astype("f"))/255.
    joint,_ = c.visible_transfer(local, residual*weight[...,None])
    require(np.isfinite(joint).all(), "Nonfinite cross-camera candidate")
    result["candidate"][roi] = rgb8(joint)
    result["weight"][roi] = weight
    edit = np.any(result["candidate"] != native, axis=-1)
    stats.update(route="cross_camera_candidate" if edit.any() else "native_no_accepted_transfer",
        anchors=[dict(raw=i,exposure=anchors[i]["exposure"],weight=p) for i,p in pairs],
        exposure_bias=bias.tolist(), target_safe=int(core.sum()), in_road_tile=int(ground.sum()),
        front_projected=int((ground & projected).sum()), front_visible=int(observed.sum()),
        front_plausible=int((observed & (confidence>0)).sum()), two_donors=int((ground & two).sum()),
        support_pixels=int((weight>0).sum()), changed_pixels=int(edit.sum()),
        core_pixels=int(core.sum()), core_uncovered=int((core & (weight == 0)).sum()),
        native_dark=int((core & (_gray(native[roi]) < 40)).sum()),
        candidate_dark=int((core & (_gray(result["candidate"][roi]) < 40)).sum()),
        outside_support_changes=int((edit & (result["weight"] == 0)).sum()),
        protected_changes=int((edit & ~static_ok).sum()),
        extrapolated_changes=int((edit[roi] & ~measured).sum()),
        outside_projection_changes=int((edit[roi] & ~observed).sum()),
        unchanged_input_edits=int((edit & ~changed).sum()), outside_a7_changes=int((edit & ~was).sum()),
        temporal=t.temporal(previous,world,weight > .50,native[roi],result["candidate"][roi]))
    require(not any(stats[k] for k in ("outside_support_changes","protected_changes","extrapolated_changes",
            "outside_projection_changes","unchanged_input_edits","outside_a7_changes")),
            "Right view crossed its allowed support")
    return result,stats


def report(rows):
    stats = t.summarize(rows)
    stats.update({k:sum(r[k] for r in rows) for k in COUNTS})
    affected = [r["raw"] for r in rows if r["native_changed"]]
    stats.update(native_changed_frames=len(affected), first_native_change=min(affected,default=None),
        last_native_change=max(affected,default=None), candidate_changed_frames=sum(bool(r["changed_pixels"]) for r in rows),
        no_dominant_changed_raw=[r["raw"] for r in rows if r["route"] == "native_no_dominant_a7"],
        no_dominant_changed_pixels=sum(r["native_changed"] for r in rows if r["route"] == "native_no_dominant_a7"),
        affected_native_only_raw=[r["raw"] for r in rows if r["native_changed"] and not r["changed_pixels"]],
        coverage_of_safe_source=(stats["support_pixels"]/stats["target_safe"] if stats["target_safe"] else None),
        changed_fraction_of_native_effect=(stats["changed_pixels"]/stats["native_changed"]
                                            if stats["native_changed"] else None))
    return stats


def build(run,probes,out):
    road_path = c.HERE.parent/"road.npz"
    require(sha(road_path) == t.ROAD, "Unexpected measured tile")
    with np.load(road_path,allow_pickle=False) as f:
        road = {k:f[k] for k in ("height","origin","step")}
    road["height"] = road["height"].astype("f")
    front = run/"native/a7_delete/front"
    folder = run/"native/a7_delete/front_right"
    camera,rows = c.source(folder,None)
    require(camera == "front_right" and len(rows) == 199, "Expected all right exposures")
    anchors,sources = front_anchors(probes,front)
    binding = dict(case="a7_delete",method="candidate",camera=camera,checkpoint=q.SHA,
        cross_camera=True, donor_camera="front",native_sha256=sha(folder/"complete.json"),
        donor_native_sha256=sha(front/"complete.json"),road_sha256=t.ROAD,probes=sources,
        code={p.name:sha(p) for p in (Path(__file__),Path(t.__file__),Path(c.__file__),
                                      q.HERE/"qwen_surface.py",c.HERE.parent/"road_patch.py")})
    if (out/"binding.json").is_file():
        require(read(out/"binding.json") == binding,"Use a fresh output for different anchors")
    else:
        out.mkdir(parents=True,exist_ok=False)
        save(out/"binding.json",binding)
    reports, previous = [], None
    for row in rows:
        raw = row["raw"]
        entry = folder/key(raw)
        native,was,owner,layers = c.arrays(entry,row)
        base = q.rgb(entry/"base.png")
        static = q.rgb(entry/"static.png") if layers is not None else None
        previous,stats = repair(row,base,native,was,owner,layers,static,road,anchors,previous)
        path,mask = [out/k/(key(raw)+".png") for k in ("frames","support")]
        alpha = np.ceil(previous["weight"].clip(0,1)*255).astype("uint8")
        for p,image,mode in ((path,previous["candidate"],"RGB"),(mask,alpha,"L")):
            if not p.exists():
                q.png(p,image)
            require(np.array_equal(c.pixels(p,mode),image),"Stored right image mismatch "+str(p))
        reports.append(dict(raw=raw,exposure=row["exposure"],path=str(path),sha256=sha(path),
            rgb_sha256=q.pixel_sha(previous["candidate"]),support=str(mask),support_sha256=sha(mask),**stats))
        if raw in anchors or raw%20 == 0:
            print("RIGHT_CROSS",raw,stats["route"],stats["changed_pixels"],stats["target_safe"],flush=True)
    summary = report(reports)
    doc = dict(binding,rows=reports,summary=summary,anchor_raws=sorted(anchors),frame_count=199,
        offline=True,human_verdict=None,training_updates=0,new_qwen_calls=0,right_qwen_calls=0,
        appearance="Restricted cross-camera candidate using existing front static C anchors only",
        support="Changed A7 dominant pixels on measured road tile, both views static and source in frame",
        static_rule="owner zero, dynamic alpha <=0.01 and W >0.5",
        temporal_metric="RGB MAE on adjacent ground reprojections with both weights >0.5")
    if not (out/"complete.json").exists():
        save(out/"complete.json",doc)
    require(read(out/"complete.json") == doc,"Conflicting completion")
    print("RIGHT_CROSS_VERIFIED",summary,flush=True)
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
