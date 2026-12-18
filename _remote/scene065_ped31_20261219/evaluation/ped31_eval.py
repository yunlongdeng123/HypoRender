"""Pure NumPy evaluation of scene-065 pedestrian 31 from S1 render packages.

Inputs are co-registered native camera images, with externally defined masks.
CHW and HWC RGB in [0,1] or uint8 are supported. The first four S1 feature
planes are not owner planes. The remaining planes are visible contributions,
in tags order. All reduction outputs are JSON primitives. Never feed the
results, projected evaluation masks or held-out photos back into training.

Use mask=None when visibility is unknown and zeros only for known negative
views. A projection is a region of interest, not a silhouette. A reference
image containing the person cannot supervise the newly uncovered background.
"""
from collections.abc import Mapping
import numpy as np

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
STAGES = {"four": (38, 51, 58, 77), "holdout": (39,), "sequence": tuple(range(48, 65)),
          "edge": (136,138,140,176), "edge_clip": tuple(range(128,145)), "edge_val": (139,),
          "a27": (182, 184, 189, 192), "full": tuple(range(199))}
CAR_TAGS = {"a9": 10, "a3": 4, "a10": 11, "a27": None}
TOL = 1.e-5


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if str(x.dtype) == "torch.bfloat16":
            x = x.float()
        x = x.numpy()
    a = np.asarray(x)
    if a.dtype.kind not in "buif" or not np.isfinite(a).all():
        raise ValueError("Expected finite real-valued input")
    return a


def _rgb(x, size=None):
    if isinstance(x, Mapping):
        x = x["render"]
    a = _array(x)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        a = a.transpose(1, 2, 0)
    if a.ndim != 3 or a.shape[-1] != 3 or (size is not None and a.shape[:2] != size):
        raise ValueError("RGB size or layout mismatch")
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.
    if a.dtype.kind != "f" or a.min() < -1 or a.max() > 2:
        raise ValueError("Expected normalized floating RGB or uint8")
    return a.astype(np.float32, copy=False)


def _hw(x, size):
    a = _array(x)
    if a.shape == (1, *size):
        a = a[0]
    if a.shape != size:
        raise ValueError("Spatial shape mismatch")
    return a


def _mask(x, size):
    if x is None:
        return None
    a = _hw(x, size)
    if a.dtype.kind == "f" and (a.min() < 0 or a.max() > 1):
        raise ValueError("Use a binary or [0,1] mask")
    return a >= .5


def _expand(m, margin=2):
    h, w = m.shape
    b = np.pad(m, margin)
    x = np.logical_or.reduce([b[:, j:j+w] for j in range(2*margin+1)])
    return np.logical_or.reduce([x[i:i+h] for i in range(2*margin+1)])


def _num(v):
    return None if v is None else round(float(v), 8)


def _stats(values):
    vs = [float(v) for v in values if v is not None]
    if not vs:
        return {"n": 0}
    return dict(n=len(vs), mean=_num(np.mean(vs)), max=_num(max(vs)), min=_num(min(vs)))


def _mae(delta, region):
    return _num(delta[region].mean(dtype=np.float64)) if region is not None and region.any() else None


def _delta(a, b):
    return np.abs(a.clip(0, 1) - b.clip(0, 1)).mean(2) * 255.


def _roi(now, old, region):
    current = _mae(now, region)
    prior = _mae(old, region) if old is not None else None
    return dict(pixels=None if region is None else int(region.sum()),
                mae=current, before_mae=prior,
                delta_mae=None if prior is None else _num(current-prior))


def _camera(camera):
    key = str(camera).upper()
    if key in ("LEFT", "RIGHT"):
        key = "FRONT_" + key
    if key.startswith("FRONT"):
        key = "CAM_" + key
    if key not in CAMERAS:
        raise ValueError("Unknown scene-065 camera")
    return key


def _owners(pkg, size, tags, ped_tag, allow_missing=False):
    vis = _array(pkg["feature"])[4:].astype(np.float32, copy=False)
    missing = allow_missing and vis.shape == (len(tags)-1, *size)
    if missing:
        vis = np.insert(vis, tags.index(ped_tag), 0., axis=0)
    if vis.shape != (len(tags), *size):
        raise ValueError("S1 feature channels must match [4 offsets] + tags")
    alpha = _hw(pkg["alpha"], size).astype(np.float32, copy=False)
    closure = float(np.max(abs(vis.sum(0) - alpha)))
    bounded = bool(vis.min() >= -TOL and alpha.max() <= 1 + TOL and alpha.min() >= -TOL)
    return vis, alpha, closure, bounded, missing


def _alignment(p, mask):
    """Use global visible mass to expose off-target duplicates, even outside ROI."""
    mass = p.sum(dtype=np.float64)
    out = dict(mass_px=_num(mass), max_visibility=_num(p.max()), off_roi_fraction=None,
               centroid_error_xy=None, roi_visibility=None, dominant_pixels=None)
    if mask is None:
        return out
    if mass > TOL:
        out["off_roi_fraction"] = _num(p[~_expand(mask)].sum(dtype=np.float64) / mass)
    if not mask.any():
        return out
    out["roi_visibility"] = _num(p[mask].mean())
    out["dominant_pixels"] = int((p[mask] > .5).sum())
    if mass > TOL:
        y, x = np.nonzero(mask)
        dx = p.sum(0, dtype=np.float64) @ np.arange(p.shape[1]) / mass - x.mean()
        dy = p.sum(1, dtype=np.float64) @ np.arange(p.shape[0]) / mass - y.mean()
        out["centroid_error_xy"] = [_num(dx), _num(dy)]
    return out


def evaluate_frame(*, raw, camera, train, reference, keep, deleted, restored, tags,
                   mask, before=None, ped_tag=1031, cars=None, mask_kind="projection",
                   background=None, background_valid=None, support=None):
    """Evaluate independent keep/delete/restore renders without mutating them.

    before is the old 35K package or image (optional in smoke). cars maps
    candidate aliases to independent reference masks. background, if supplied,
    must be an independent aligned view of the vacated region with valid pixels.
    support is an optional HW map of same-frame LiDAR confidence, [0,1].
    """
    if not isinstance(raw, (int, np.integer)) or not 0 <= raw <= 198:
        raise ValueError("Expected raw in [0,198]")
    if not isinstance(train, (bool, np.bool_)) or train != (raw % 5 != 4):
        raise ValueError("S1 holdout must be raw % 5 == 4")
    if (background is None) != (background_valid is None):
        raise ValueError("Supply both independent background and validity mask")
    tags = tuple(map(int, tags))
    if len(set(tags)) != len(tags) or 0 not in tags or ped_tag == 0 or ped_tag not in tags:
        raise ValueError("Static and unique pedestrian tags are required")
    if mask_kind not in ("projection", "silhouette", "box", "lidar", "semantic"):
        raise ValueError("Unknown reference region type")
    camera = _camera(camera)
    ref = _rgb(reference)
    size = ref.shape[:2]
    img, gone, replay = (_rgb(pkg, size) for pkg in (keep, deleted, restored))
    m = _mask(mask, size)
    positive = m is not None and m.any()
    state = "unknown" if m is None else ("roi" if positive else "negative")
    now = _delta(img, ref)
    old = None if before is None else _delta(_rgb(before, size), ref)
    change = _delta(img, gone)
    v, a, c, b, _ = _owners(keep, size, tags, ped_tag)
    dv, _, dc, db, omitted = _owners(deleted, size, tags, ped_tag, True)
    rv, ra, rc, rb, _ = _owners(restored, size, tags, ped_tag)
    i = tags.index(ped_tag)
    # The appended channel is alpha minus visible static/vehicle weights.
    # Do not let roundoff over 153,600 pixels move a far pedestrian's centroid.
    p = np.where(v[i] > TOL, v[i].clip(0, 1), 0.)
    closure = max(c, dc, rc)
    restore_max = float(max(abs(img - replay).max(), abs(a - ra).max(), abs(v - rv).max()))
    deleted_max = float(abs(dv[i]).max())
    failures, review = [], []
    if not (b and db and rb) or closure > TOL:
        failures.append("owner_closure_or_bounds")
    if restore_max > TOL:
        failures.append("restore_mismatch")
    if deleted_max > TOL:
        failures.append("owner_after_deletion")
    if state == "negative" and p.max() > TOL:
        failures.append("owner_in_negative_view")
    if state == "unknown":
        review.append("unknown_region")
    if before is None:
        review.append("missing_35k")
    owner = _alignment(p, m)
    owner["static_roi_mean"] = _mae(v[tags.index(0)], m)
    if support is not None:
        weights = _hw(support, size).astype(np.float64)
        if weights.min() < 0 or weights.max() > 1:
            raise ValueError("LiDAR confidence must be in [0,1]")
        if weights.any() and (not positive or weights[~_expand(m)].any()):
            raise ValueError("LiDAR evidence inconsistent with pedestrian projection")
        if weights.any():
            owner["lidar"] = dict(points=int(np.count_nonzero(weights)),
                                  weighted_visibility=_num(np.average(p, weights=weights)),
                                  weighted_mae=_num(np.average(now, weights=weights)),
                                  old_mae=None if old is None else _num(np.average(old, weights=weights)))
            if (weights >= .5).any() and p[weights >= .5].max() <= TOL:
                failures.append("no_owner_on_high_confidence_support")
    if positive:
        if p[m].max() <= TOL:
            review.append("no_visible_owner_in_roi")
        if change[m].max() <= 255 * TOL:
            review.append("no_rgb_response_in_roi")
        if mask_kind == "silhouette" and "no_visible_owner_in_roi" in review:
            failures.append("visible_person_missing")
    roi = _roi(now, old, m)
    if roi["delta_mae"] is not None and roi["delta_mae"] > 0:
        review.append("person_region_regression")
    outside = None if m is None else ~_expand(m)
    delete = dict(owner_max=_num(deleted_max), channel_omitted=bool(omitted),
                  roi_mae_change=_mae(change, m), outside_mae_change=_mae(change, outside),
                  outside_changed_gt1=None if outside is None else int((change[outside] > 1).sum()),
                  static_after_mean=_mae(dv[tags.index(0)], m),
                  unchanged_fraction=None if not positive else _num((change[m] <= 1).mean()))
    if delete["outside_changed_gt1"]:
        review.append("delete_changes_outside_roi")
    # A retained photometric match to the real person after deletion is a
    # warning proxy. It cannot prove the hidden ground or a genuine ghost.
    if positive:
        close = _delta(gone, ref)[m] <= 2.
        delete["retained_reference_fraction"] = _num((close & (change[m] <= 1.)).mean())
    bg_roi = None
    if positive and background is not None:
        bg_roi = m & _mask(background_valid, size)
        bg = _rgb(background, size)
        delete["background"] = _roi(_delta(gone, bg), _delta(img, bg), bg_roi)
        if bg_roi.any() and delete["background"]["delta_mae"] >= 0:
            review.append("no_improvement_against_clean_background")
    delete["background_valid_px"] = 0 if bg_roi is None else int(bg_roi.sum())
    if positive and delete["background_valid_px"] < roi["pixels"]:
        review.append("incomplete_clean_background")
    vehicle = {}
    cars = {} if cars is None else cars
    for key, tag in CAR_TAGS.items():
        region = _mask(cars.get(key), size)
        stats = _roi(now, old, region)
        stats["delete_mae_change"] = _mae(change, region)
        stats["visible_mean"] = None if tag not in tags else _mae(v[tags.index(tag)], region)
        if stats["delta_mae"] is not None and stats["delta_mae"] > 0:
            review.append(key + "_region_regression")
        vehicle[key] = stats
    return dict(raw=int(raw), camera=camera, split="train" if train else "heldout",
                size_hw=list(size), mask_kind=mask_kind, region=state,
                ped_tag=int(ped_tag), owner=owner, person=roi, delete=delete,
                vehicles=vehicle, image=_roi(now, old, np.ones(size, bool)),
                closure_max=_num(closure), restore_max=_num(restore_max),
                failures=failures, review=review)


def _temporal(rows):
    """Adjacent same-camera pairs only. Cross-split transitions stay separate."""
    pairs = []
    by_key = {(r["raw"], r["camera"]): r for r in rows}
    for r in rows:
        s = by_key.get((r["raw"]-1, r["camera"]))
        if s is None:
            continue
        split = r["split"] if r["split"] == s["split"] else "mixed"
        x, y = (t["owner"]["centroid_error_xy"] for t in (s, r))
        jitter, drift = None, None
        if x is not None and y is not None:
            jitter = _num(np.linalg.norm(np.subtract(x, y)))
            drift = _num(abs(r["person"]["mae"]-s["person"]["mae"]))
        both = s["region"] == r["region"] == "roi"
        pairs.append(dict(raw=r["raw"], camera=r["camera"], split=split, roi_pair=both,
                          missing=both and jitter is None, residual_motion_px=jitter,
                          roi_mae_change=drift))
    result = {}
    for split in ("train", "heldout", "mixed"):
        sub = [p for p in pairs if p["split"] == split]
        valid = [p for p in sub if p["residual_motion_px"] is not None]
        result[split] = dict(pairs=len(sub), roi_pairs=sum(p["roi_pair"] for p in sub),
                             missing_owner_pairs=sum(p["missing"] for p in sub),
                             residual_motion_px=_stats(p["residual_motion_px"] for p in sub),
                             roi_mae_change=_stats(p["roi_mae_change"] for p in sub),
                             worst=max(valid, key=lambda p: p["residual_motion_px"], default=None))
    return result


def _group(sub):
    pos = [r for r in sub if r["region"] == "roi"]
    return dict(frames=len(sub), roi_frames=len(pos),
                unknown=sum(r["region"] == "unknown" for r in sub),
                negative=sum(r["region"] == "negative" for r in sub),
                old_35k_pairs=sum(r["image"]["before_mae"] is not None for r in sub),
                failures=sum(bool(r["failures"]) for r in sub),
                person_delta_mae=_stats(r["person"]["delta_mae"] for r in pos),
                person_regressions=sum("person_region_regression" in r["review"] for r in pos),
                missing_owner=sum("no_visible_owner_in_roi" in r["review"] for r in pos),
                without_clean_bg=sum("incomplete_clean_background" in r["review"] for r in pos),
                off_roi_fraction=_stats(r["owner"]["off_roi_fraction"] for r in pos),
                owner_roi_mean=_stats(r["owner"]["roi_visibility"] for r in pos),
                vehicle_delta_mae={k: _stats(r["vehicles"][k]["delta_mae"] for r in sub)
                                   for k in CAR_TAGS})


def summarize(rows, stage="four"):
    """Summarize a probe. Engineering consistency cannot authorize promotion."""
    if stage == "clip":
        stage = "sequence"
    if stage not in (*STAGES, "smoke"):
        raise ValueError("Unknown stage")
    rows = sorted(rows, key=lambda r: (r["raw"], CAMERAS.index(r["camera"])))
    if not rows:
        raise ValueError("No evaluated frames")
    keys = {(r["raw"], r["camera"]) for r in rows}
    if len(keys) != len(rows) or len({(r["ped_tag"], tuple(r["size_hw"]), r["mask_kind"])
                                       for r in rows}) != 1:
        raise ValueError("Duplicate frames or inconsistent probe metadata")
    raws = STAGES.get(stage, sorted({r["raw"] for r in rows}))
    expected = {(i, c) for i in raws for c in CAMERAS}
    if keys - expected:
        raise ValueError("Unexpected raw for this stage")
    missing = sorted(expected - keys)
    failures = sum(bool(r["failures"]) for r in rows)
    return dict(stage=stage, frames=len(rows), expected=len(expected), missing=missing,
                engineering_ok=not missing and not failures,
                decision="reject" if failures else ("incomplete" if missing else "review"),
                scope="offline_only", mae_units="8bit RGB", closure_restore_tolerance=TOL,
                splits={k: _group([r for r in rows if r["split"] == k])
                        for k in ("train", "heldout")},
                temporal=_temporal(rows), rows=rows)
