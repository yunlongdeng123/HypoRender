"""Original-time A7 right sensor. Read verified right Qwen predictions only.

python -Bu single/refine_right.py single/r2 single/r2/q_right NEW_OUT [--extra MORE...]
Input geometry and prediction viewpoint are front_right. The frozen appearance
reference in static C remains front. No model calls or changes to the roster.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import refine as r
from refine import t, c, q, key, read, save, require, sha, rgb8, _gray, _smooth


def load_right(probes,folder,rows):
    anchors, sources = {}, []
    for path in probes:
        doc = c.finish(path,False)
        require(doc["camera"] == "front_right" and doc["reference_camera"] == "front"
                and doc["fixed_reference"] == q.FIXED,"Wrong sensor or appearance prior")
        source = Path(read(path/"prepared.json")["source"])
        jobs = read(path/"manifest.json")["jobs"]
        sources.append(dict(path=str(path),complete_sha256=sha(path/"complete.json"),
                            raw=[j["raw"] for j in jobs],calls=doc["calls"],reused=doc["reused"]))
        for job in jobs:
            i = job["raw"]
            name = key(i)
            original = read(source/name/"receipt.json")
            row = rows[i]
            require(job["new_source_binding"]["camera"] == "front_right"
                    and all(row[k] == original[k] for k in
                        ("camera","K","exposure","base","rgb","edit","source","target"))
                    and row["files"]["static.png"] == original["files"]["static.png"],
                    "Mismatched right anchor "+name)
            h = doc["predictions"][name]["png_sha256"]
            if i in anchors:
                require(anchors[i]["sha"] == h,"Conflicting predictions "+name)
                continue
            static = q.rgb(folder/name/"static.png").astype("f")
            delta = c.aligned_delta(q.rgb(path/job["output"]),q.rgb(path/job["primary"]))
            anchors[i] = dict(K=np.asarray(row["K"]),T=np.asarray(row["camera"]),sha=h,
                              clean=np.clip(static+255.*delta,0.,255.))
    require(anchors,"No right-camera anchors")
    return anchors,sources


def projected(raw,world,x,y,anchors):
    """Interpolate only in-bounds samples. In particular do not repeat column 0."""
    pairs = t.neighbors(raw,sorted(anchors))
    color = np.zeros_like(world,dtype="f")
    mass = np.zeros(x.shape,"f")
    left = np.zeros(x.shape,bool)
    vertical = np.zeros_like(left)
    both = np.zeros(x.shape,"uint8")
    for i,p in pairs:
        a = anchors[i]
        if i == raw:
            # Exact integer indexing avoids tiny negative reprojection errors at x=0.
            sampled, valid = a["clean"][y,x], np.ones_like(left)
        else:
            uv,valid = t.project(world,a["K"],a["T"])
            left |= uv[...,0] < 0
            vertical |= (uv[...,1] < 0) | (uv[...,1] > 319)
            sampled = cv2.remap(a["clean"],uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        w = (valid*p).astype("f")
        color += sampled*w[...,None]
        mass += w
        both += valid
    return color/np.maximum(1.e-7,mass[...,None]),mass,left,vertical,both,pairs


COUNTS = ("native_changed","changed_owner","safe_core","left_column_core","left_column_changed",
          "projectable","two_anchors","no_ground","missed_x_negative","missed_vertical",
          "missed_fov","outside_projection_changes","direct_anchor_changes","unchanged_frame_edits")


def repair(row,base,native,was,before,owner,layers,static,road,anchors,previous):
    raw = row["raw"]
    changed = np.any(native != base,axis=2)
    seed = changed & was
    require(int(changed.sum()) == row["changed"] and np.array_equal(was,before == 8),
            "Capture mismatch "+key(raw))
    result,stats = t.transfer(row,native,was,owner,None,None,road,{},None)
    stats.update({k:0 for k in COUNTS})
    stats.update(native_changed=int(changed.sum()),changed_owner=int(seed.sum()),
                 mixed_dynamic_changes=0,nonstatic_owner_changes=0,opaque_changes=0,
                 nonstatic_max_error=0.,matched=None)
    if not changed.any() or layers is None or not seed.any():
        stats["route"] = ("native_unchanged" if not changed.any() else
                          "native_no_dominant_a7" if layers is None else "native_no_changed_owner")
        return result,stats
    roi,scale,lower = t.window(seed)
    y,x = np.mgrid[roi]
    world,valid,direct = t.ground(result["K"],result["T"],road,x,y)
    clean,mass,left,vertical,count,pairs = projected(raw,world,x,y,anchors)
    hit = valid & (mass > 0.)
    dist = cv2.distanceTransform(hit.astype("uint8"),cv2.DIST_L2,5)
    projection = _smooth(dist/2.)*_smooth(mass/.4)
    # A partial A7 at the edge does not justify replacing a whole neighbouring
    # dark patch. Limit the feather and contact extension by apparent width.
    width = np.percentile(x[seed[roi]],99)-np.percentile(x[seed[roi]],1)+1.
    size = min(scale,max(12.,2.5*width))
    donor,weight,bias = r.field(seed[roi],static[roi],clean,owner[roi],size,y,lower,projection)
    reach = cv2.distanceTransform((~seed[roi]).astype("uint8"),cv2.DIST_L2,5)
    weight *= _smooth(1.-reach/np.clip(.45*width+2.,3.,12.))
    w = layers["static_visible"]
    dynamic = layers["alpha"]-w
    # At the left edge there can be several vehicles in only a few columns.
    # Keep all non-static dominant pixels byte-identical, including A3. On
    # static-dominant mixed pixels transport only the visible static residual.
    locked = (owner != 0) | ((before != 8) & (before != 0)) | (dynamic >= .45) | (w <= 0)
    weight *= _smooth((.45-dynamic[roi])/.31)
    weight[locked[roi] | ~hit] = 0.
    result["weight"][roi] = weight
    local = {k:layers[k][roi] for k in ("rgb_linear","static_alpha","static_visible")}
    joint,correction = c.visible_transfer(local,(donor-static[roi].astype("f"))/255.*weight[...,None])
    error = float(abs((joint-correction)-local["rgb_linear"]).max())
    require(np.isfinite(joint).all() and error < 1.e-6,"Invalid static transport")
    result["candidate"][roi] = rgb8(joint)
    edit = np.any(result["candidate"] != native,axis=2)
    safe = ~locked[roi]
    core = seed[roi] & safe
    eligible = core & valid
    temporal = t.temporal(previous,world,weight>.5,native[roi],result["candidate"][roi])
    diagnostic = r.diagnostics(native[roi],result["candidate"][roi],seed[roi],safe,
                               np.zeros_like(weight),weight)
    for name,col in (("before","native_mae"),("after","candidate_mae")):
        diagnostic[name]["temporal"] = dict(overlap=temporal["overlap"],candidate_mae=temporal[col])
    stats.update(route=("right_anchor" if raw in anchors else "right_reprojected")
                       if edit.any() else "native_no_accepted_transfer",
        anchors=[dict(raw=i,weight=p) for i,p in pairs],exposure_bias=bias.tolist(),
        safe_core=int(core.sum()),core_pixels=int(core.sum()),core_uncovered=int((core & (weight==0)).sum()),
        left_column_core=int((core & (x==0)).sum()),left_column_changed=int(edit[:,0].sum()),
        projectable=int((core & hit).sum()),two_anchors=int((eligible & (count==2)).sum()),
        no_ground=int((core & ~valid).sum()),missed_fov=int((eligible & ~hit).sum()),
        missed_x_negative=int((eligible & ~hit & left).sum()),
        missed_vertical=int((eligible & ~hit & vertical).sum()),
        support_pixels=int((weight>0).sum()),changed_pixels=int(edit.sum()),
        direct_anchor_changes=int(edit.sum()) if raw in anchors else 0,
        shoulder_changes=int((edit & ~was).sum()),extrapolated_changes=int((edit[roi] & ~direct).sum()),
        protected_changes=int((edit & locked).sum()),opaque_changes=int((edit & (w==0)).sum()),
        nonstatic_owner_changes=int((edit & (owner!=0)).sum()),
        mixed_dynamic_changes=int((edit & (dynamic>.01)).sum()),nonstatic_max_error=error,
        outside_projection_changes=int((edit[roi] & ~hit).sum()),
        outside_support_changes=int((edit & (result["weight"]==0)).sum()),
        native_dark=int((core & (_gray(native[roi])<40.)).sum()),
        candidate_dark=int((core & (_gray(result["candidate"][roi])<40.)).sum()),
        temporal=temporal,matched=diagnostic)
    require(not any(stats[k] for k in ("outside_projection_changes","protected_changes",
            "outside_support_changes","nonstatic_owner_changes")),"Right transfer leakage")
    return result,stats


def summary(rows):
    report = r.summarize(rows)
    report.update({k:sum(row[k] for row in rows) for k in COUNTS})
    n = report["safe_core"]
    report.update(native_changed_frames=sum(bool(row["native_changed"]) for row in rows),
        candidate_changed_frames=sum(bool(row["changed_pixels"]) for row in rows),
        no_dominant_changed_raw=[row["raw"] for row in rows if row["route"]=="native_no_dominant_a7"],
        retained_affected_raw=[row["raw"] for row in rows if row["native_changed"] and not row["changed_pixels"]],
        core_support_fraction=(n-report["core_uncovered"])/n if n else None)
    return report


def build(run,probes,out):
    path = c.HERE.parent/"road.npz"
    require(sha(path) == t.ROAD,"Road height tile changed")
    with np.load(path,allow_pickle=False) as f:
        road = {k:f[k] for k in ("height","origin","step")}
    road["height"] = road["height"].astype("f")
    folder = run/"native/a7_delete/front_right"
    camera,rows = c.source(folder,None)
    require(camera == "front_right" and len(rows)==199,"Expected complete right sensor")
    anchors,sources = load_right(probes,folder,rows)
    binding = dict(case="a7_delete",method="candidate",camera=camera,checkpoint=q.SHA,
        variant="same_sensor_static_residual",native_sha256=sha(folder/"complete.json"),
        road_sha256=t.ROAD,probes=sources,donor_camera=camera,reference_camera="front",
        code={p.name:sha(p) for p in (Path(__file__),Path(r.__file__),Path(t.__file__),Path(c.__file__),
                                     q.HERE/"qwen_surface.py",c.HERE.parent/"road_patch.py")})
    if (out/"binding.json").exists():
        require(read(out/"binding.json")==binding,"Use a fresh output for new inputs")
    else:
        out.mkdir(parents=True,exist_ok=False)
        save(out/"binding.json",binding)
    reports,previous = [],None
    for row in rows:
        i = row["raw"]
        entry = folder/key(i)
        native,was,owner,layers = c.arrays(entry,row)
        static = q.rgb(entry/"static.png") if layers is not None else None
        before = c.pixels(entry/"base_owner.png","L")
        previous,stats = repair(row,q.rgb(entry/"base.png"),native,was,before,owner,
                                layers,static,road,anchors,previous)
        if not row["changed"]:
            stats["unchanged_frame_edits"] = int(np.any(previous["candidate"] != native,axis=2).sum())
            require(not stats["unchanged_frame_edits"],"Unedited frame changed")
        target,mask = [out/k/(key(i)+".png") for k in ("frames","support")]
        alpha = np.ceil(previous["weight"].clip(0.,1.)*255).astype("uint8")
        for p,image,mode in ((target,previous["candidate"],"RGB"),(mask,alpha,"L")):
            if not p.exists():
                q.png(p,image)
            require(np.array_equal(c.pixels(p,mode),image),"Output mismatch "+str(p))
        reports.append(dict(raw=i,path=str(target),sha256=sha(target),rgb_sha256=q.pixel_sha(previous["candidate"]),
                            support=str(mask),support_sha256=sha(mask),**stats))
        if i in anchors or i%20 == 0:
            print("A7_RIGHT",i,stats["route"],stats["changed_pixels"],stats["missed_fov"],flush=True)
    stats = summary(reports)
    doc = dict(binding,rows=reports,frame_count=len(rows),summary=stats,anchor_raws=sorted(anchors),
        anchor_predictions=len(anchors),new_qwen_calls=0,training_updates=0,human_verdict=None,offline=True,
        appearance="Right-view static C anchors with the frozen front road reference, not per-frame inference",
        support="Changed dominant A7 source plus a bounded feather, static target only, no image border replication",
        projection="Measured road height with border-height extension, counted separately",
        comparison="Matched native versus same-sensor candidate on candidate contours and adjacent road warps")
    if not (out/"complete.json").exists():
        save(out/"complete.json",doc)
    require(read(out/"complete.json")==doc,"Conflicting right candidate")
    print("A7_RIGHT_VERIFIED",stats,flush=True)
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("probe",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--extra",nargs="+",type=Path,default=[])
    args = cli.parse_args()
    cv2.setNumThreads(1)
    build(args.root.resolve(),[p.resolve() for p in [args.probe]+args.extra],args.out.resolve())
