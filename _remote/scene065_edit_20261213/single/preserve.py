"""Keep unedited ReCam pixels outside the original-time foreground intervention.

python -Bu single/preserve.py single/r2 a9_speed
python -Bu single/preserve.py single/r2 a7_delete

Only same-raw physical ownership and renderer/condition differences determine
the blend. ReCam RGB never determines whether a vehicle exists or a mask grows.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
KEEP = Path("/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211/recam/merged/keep/CAM_FRONT")
CH = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CASES = {"a9_speed": 10, "a7_delete": 8}
W, H = 832, 480
# A documented visual check in raw119 of the original keep ReCam.
PEDESTRIAN = (221, 275, 267, 332)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p, d):
    data = (json.dumps(d, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if p.is_file():
        check(p.read_bytes() == data, f"Conflict with existing result {p}")
        return
    temp = p.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(p)


def load(path, expected, mask=False, small=False):
    data = Path(path).read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, f"Source changed {path}")
    with Image.open(io.BytesIO(data)) as im:
        check(im.mode == ("L" if mask else "RGB") and im.format == "PNG" and
              im.size == ((480, 320) if small else (W, H)), f"Bad frame {path}")
        if small:
            filt = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
            im = im.resize((832, 555), filt).crop((0, 38, W, 38 + H))
        return np.array(im)


def save(path, image):
    if not path.is_file():
        temp = path.with_suffix(".tmp.png")
        Image.fromarray(image).save(temp, compress_level=2)
        temp.replace(path)
    h = sha(path)
    check(np.array_equal(load(path, h, mask=image.ndim == 2), image), f"PNG mismatch {path}")
    return h


def smooth(t):
    a = np.clip(t, 0, 1)
    return a*a*(3-2*a)


def distance(mask):
    if not mask.any():
        return np.full(mask.shape, 1.e4, np.float32)
    return cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)


def delta(a, b):
    return cv2.absdiff(a, b).max(axis=2)


def field(tag, before, after, base, native, condition, edited):
    """Conservative inner support, then one bounded connected shoulder."""
    core = (before == tag) | (after == tag)
    stable = (before == after) & (before != 0) & (before != tag)
    diff = np.maximum(delta(base, native), delta(base, condition))
    empty = np.zeros_like(core)
    if not edited or not core.any():
        return np.zeros_like(before), empty, stable, empty, empty
    # Renderer shadows and newly conditioned asphalt are measured on the same
    # native exposure. A disconnected change cannot extend this envelope.
    size = np.sqrt(float(core.sum()))
    inside = float(np.clip(.038*size + 1.5, 2.5, 9.))
    falloff = float(np.clip(.058*size + 3, 5., 16.))
    dist = distance(core)
    static = (before == 0) & (after == 0)
    exposed = (before != after) & (dist <= inside + 2) & (diff > 2)
    # Roof-level differences cannot justify importing distant junction traffic.
    # Permit the long shadow/apron only toward the projected ground contact.
    top, bottom = np.percentile(np.nonzero(core)[0], (4, 96))
    ground = smooth((np.arange(H)[:, None]-top)/max(8., .60*(bottom-top)))
    limit = np.clip(.42*size + 4, 12, 96) * ground + (inside+2) * (1-ground)
    evidence = static & (diff >= 3) & (dist <= limit)
    density = cv2.boxFilter(evidence.astype("float32"), -1, (5, 5), normalize=True)
    # Reject subpixel roundoff and isolated pepper, while preserving coherent
    # shadow changes and road repairs close to the vacated silhouette.
    evidence &= (density >= .24) | ((diff >= 18) & (density >= .12))
    graph = evidence | exposed | (dist <= inside)
    linked = cv2.dilate(graph.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool) & ~stable
    _, labels = cv2.connectedComponents(linked.astype("uint8"), connectivity=8)
    shadow = evidence & np.isin(labels, np.unique(labels[core]))
    support = core | exposed | shadow
    ds = distance(support)
    alpha = 1. - smooth((ds - inside) / falloff)
    # When a non-target foreground touches the intervention, leave that
    # foreground byte-identical. Only blend on the target side of the edge.
    if stable.any():
        alpha = np.minimum(alpha, smooth(distance(stable) / min(7., falloff)))
    alpha[core | exposed] = 1
    alpha[stable] = 0
    check(not (core & stable).any() and np.isfinite(alpha).all(), "Invalid support")
    return np.rint(255 * alpha).astype(np.uint8), core, stable, shadow, exposed


def blend(keep, recam, alpha):
    # Exact original and edited endpoints. Intermediate computations fit uint16.
    w = alpha.astype(np.uint16)[..., None]
    return ((recam*w + keep*(255-w) + 127)//255).astype(np.uint8)


def stats(x):
    if len(x) == 0:
        return None
    return dict(mean=round(float(np.mean(x)), 4), p95=round(float(np.percentile(x, 95)), 4),
                peak=round(float(np.max(x)), 4))


def edge_cost(keep, recam, alpha):
    """Upper bound of local extra contrast from spatially varying blend weights."""
    difference = cv2.absdiff(keep, recam).mean(axis=2).astype("float32")
    f = alpha.astype("float32")/255
    extra = []
    for axis in (0, 1):
        a = np.abs(np.diff(f, axis=axis))
        xx = ((difference[1:] + difference[:-1]) if axis == 0 else
              (difference[:, 1:] + difference[:, :-1]))*.5
        extra.append((a * xx)[a > 0])
    return stats(np.concatenate(extra))


def evaluate(i, tag, keep, recam, before, after, base, native, condition, edited, prev=None):
    alpha, core, stable, shadow, exposed = field(tag, before, after, base, native, condition, edited)
    out = blend(keep, recam, alpha)
    exterior = alpha == 0
    recess = (before == tag) & (after != tag) & core
    enter = (after == tag) & (before != tag) & core
    relevant = core | exposed
    same = delta(out, keep)
    retained = delta(out, recam)
    changed = same > 0
    check(not np.any(changed & (exterior | stable)), f"Exterior or protected foreground changed {i}")
    check(not np.any((retained > 0) & relevant) and not np.any(relevant & (alpha < 255)),
          f"Baseline leaked back into foreground {i}")
    check(not np.any(changed) or edited, f"Control changed {i}")
    check(float((alpha > 0).mean()) < .40, f"Excessive edit area {i}")
    rawdiff = delta(keep, recam)
    report = dict(raw=i, active=bool(edited), core_pixels=int(core.sum()),
                  vacated_pixels=int(recess.sum()), entered_pixels=int(enter.sum()),
                  core_mismatch=int((relevant & (retained > 0)).sum()),
                  shadow_pixels=int(shadow.sum()), shadow_full_pixels=int((shadow & (alpha == 255)).sum()),
                  stable_foreground_pixels=int(stable.sum()),
                  stable_foreground_changed=int((stable & changed).sum()),
                  stable_foreground_drift_in_recam=int((stable & (rawdiff > 0)).sum()),
                  exterior_pixels=int(exterior.sum()), exterior_changed=int((exterior & changed).sum()),
                  exterior_drift_in_recam=int((exterior & (rawdiff > 0)).sum()),
                  support_pixels=int((alpha > 0).sum()), changed_pixels=int(changed.sum()),
                  soft_pixels=int(((alpha > 0) & (alpha < 255)).sum()),
                  edge_added_contrast=edge_cost(keep, recam, alpha))
    if i == 119:
        x0, y0, x1, y1 = PEDESTRIAN
        sl = np.s_[y0:y1, x0:x1]
        report["pedestrian"] = dict(xyxy=list(PEDESTRIAN), pixels=int(changed[sl].size),
                                   recam_changed=int((rawdiff[sl] > 0).sum()),
                                   protected_changed=int(changed[sl].sum()),
                                   max_abs_change=int(same[sl].max()))
        check(not changed[sl].any(), "raw119 pedestrian reference region altered")
    for key, region in (("previous_footprint", recess), ("new_footprint", enter)):
        report[key] = dict(keep_differs=int((region & (rawdiff > 0)).sum()),
                           keep_pixel_leak=int((region & (rawdiff > 0) & (same == 0)).sum()))
    if prev is not None:
        last_weight, last_out, last_keep, last_recam = prev
        weight_jump = cv2.absdiff(alpha, last_weight).astype("float32")/255
        band = ((alpha > 0) | (last_weight > 0)) & ((alpha < 255) | (last_weight < 255))
        # An upper bound for the *extra* frame difference caused by a moving
        # mask, separated from motion already present in each video.
        disagreement = cv2.absdiff(keep, recam).mean(axis=2)
        report["transition"] = dict(
            area_change=int((alpha > 0).sum()) - int((last_weight > 0).sum()),
            support_xor=int(((alpha > 0) != (last_weight > 0)).sum()),
            feather_band=int(band.sum()), change_from_weight=stats((disagreement*weight_jump)[band]),
            band_mae={k:round(float(cv2.absdiff(a, b)[band].mean()), 4) if band.any() else None
                      for k,a,b in (("protected", out, last_out), ("keep", keep, last_keep),
                                    ("recam", recam, last_recam))})
    return out, alpha, report


def inputs(root, case, keep):
    folder = root / "native" / case / "front"
    output = root / "outputs" / case / "recam/front/complete.json"
    plan = HERE / "speed.json"
    files = dict(keep=keep / "complete.json", native=folder / "complete.json", recam=output,
                 gate=root / "gate.json", speed=plan)
    meta = {k:read(p) for k,p in files.items()}
    raw, base, result = meta["native"], meta["keep"], meta["recam"]
    count = result["frames"]
    method = "candidate" if case == "a7_delete" else "native"
    if method != "native":
        files["candidate"] = root / "outputs" / case / method / "front/complete.json"
        meta["candidate"] = read(files["candidate"])
    check(count in (121, 199) and result["method"] == "recam" and result["input_method"] == method
          and result["gate_sha256"] == sha(files["gate"]) and result["training"] == 0,
          "Wrong edited stream")
    check(raw["probe"] is False and raw["training"] == 0 and base["checkpoint_sha256"] == CH
          and base["camera"] == "CAM_FRONT" and base["route"] == "keep"
          and base["status"] == "RECAM_199_COMPLETE" and base["physical_offset_m"] == 0,
          "Wrong native or keep source")
    for k in ("native", "recam") + (("candidate",) if method == "candidate" else ()):
        doc = meta[k]
        check(doc["checkpoint"] == CH and doc["case"] == case and doc["camera"] == "front"
              and [r["raw"] for r in doc["rows"]] == list(range(count if k == "recam" else 199)),
              f"Wrong source {k}")
    check([r["raw"] for r in base["rows"]] == list(range(199)), "Invalid keep time base")
    if method == "candidate":
        check(meta["candidate"]["method"] == method, "Missing road refinement")
    else:
        check(raw["pins"]["speed.json"] == sha(plan), "Different a9 plan")
    cut = result["join"]["first_of_second"] if count == 199 else count
    check((count == 121 or 78 <= cut <= 120) and len(result["windows"]) == (2 if count == 199 else 1),
          "Invalid window count or seam")
    for j, start in enumerate((0, 78) if count == 199 else (0,)):
        w = root / "recam" / case / "front" / method / str(start) / "formal/complete.json"
        proof = read(w)
        ident = proof["identity"]
        pair = Path(proof["pair_path"])
        check(sha(w) == result["windows"][j]["complete"] and sha(pair) == ident["pair_sha256"]
              and proof["phase"] == "formal" and ident["checkpoint_sha256"] == CH
              and ident["case"] == case and ident["camera"] == "front" and ident["method"] == method
              and ident["steps"] == len(proof["calls"]) == proof["finite_model_outputs"] == 50
              and ident["raw_start"] == start and ident["seed"] == 0 and ident["offset_m"] == 0,
              "Wrong ReCam inference")
        ticket = read(pair)
        check(ticket["input_sha"] == sha(files[method]) and ticket["raw_capture_sha"] == sha(files["native"])
              and len(proof["frames"]) == len(ticket["rows"]) == 121, "Wrong physical input")
        for idx, img in enumerate(proof["frames"]):
            i = start + idx
            if (i < cut) != (j == 0):
                continue
            row = result["rows"][i]
            check(row["path"] == img["path"] and row["sha256"] == img["sha256"]
                  and img["key"] == f"raw{i:03d}" and ticket["rows"][idx]["raw"] == i,
                  f"Wrong ReCam donor {i}")
    return meta, folder, files, {k:sha(v) for k,v in files.items()}


def run(root, case, keep=KEEP):
    check(case in CASES, "Only front a9 speed or a7 deletion")
    cv2.setNumThreads(1)
    meta, folder, files, pins = inputs(root, case, keep)
    count = meta["recam"]["frames"]
    dest = root / "preserve" / case / str(count)
    dest.mkdir(parents=True, exist_ok=True)
    binding = dict(case=case, checkpoint=CH, camera="front", method="protected",
                   code_sha256=sha(Path(__file__)), source=pins, frames=count)
    write(dest / "binding.json", binding)
    rows, metrics, prev = [], [], None
    for i in range(count):
        capture = meta["native"]["rows"][i]
        orig = meta["keep"]["rows"][i]
        now = meta["recam"]["rows"][i]
        frame = folder / f"raw{i:03d}"
        motion = meta["speed"]["rows"][i]
        edit = dict(actor="a7", remove=True) if case == "a7_delete" else dict(
            actor="a9", move=motion["a9_delta_map_m"])
        check(capture["edit"] == edit and capture["gold_error"] == 0
              and read(frame / "receipt.json") == capture, f"Wrong intervention {i}")
        check(orig["camera"] == "CAM_FRONT" and orig["stage"] == "recam" and orig["donor_raw"] == i
              and orig["offset_m"] == 0, f"Wrong keep frame {i}")
        def field_image(name, mask=False):
            return load(frame / name, capture["files"][name], mask=mask, small=True)
        base, native = field_image("base.png"), field_image("native.png")
        before, after = field_image("base_owner.png", True), field_image("owner.png", True)
        check(case != "a7_delete" or not (after == 8).any(), f"Remaining a7 {i}")
        condition = native
        if "candidate" in meta:
            candidate = meta["candidate"]["rows"][i]
            condition = load(candidate["path"], candidate["sha256"], small=True)
        old = load(orig["frame_path"], orig["frame_sha256"])
        recam = load(now["path"], now["sha256"])
        active = bool(capture["changed"] or not np.array_equal(base, condition))
        if case == "a9_speed" and not any(motion["a9_delta_map_m"]):
            check(not active and np.array_equal(before, after), "Identity moved")
        out, alpha, report = evaluate(i, CASES[case], old, recam, before, after, base, native,
                                      condition, active, prev)
        prev = (alpha, out, old, recam)
        target = dest / f"raw{i:03d}.png"
        mask = dest / f"raw{i:03d}_weight.png"
        rows.append(dict(raw=i, path=str(target), sha256=save(target, out),
                         mask_path=str(mask), mask_sha256=save(mask, alpha)))
        metrics.append(report)
        if i % 25 == 0:
            print("protected", case, i, "/", count, flush=True)
    check(all(sha(v) == pins[k] for k,v in files.items()), "Changed inputs during processing")
    keys = ("core_pixels", "vacated_pixels", "entered_pixels", "core_mismatch", "exterior_pixels",
            "exterior_changed", "stable_foreground_pixels", "stable_foreground_changed",
            "stable_foreground_drift_in_recam", "exterior_drift_in_recam", "changed_pixels",
            "support_pixels", "shadow_pixels", "shadow_full_pixels")
    totals = {k:sum(r[k] for r in metrics) for k in keys}
    def worst(fn):
        return sorted([(r["raw"], x) for r in metrics if (x := fn(r)) is not None],
                      key=lambda x:-x[1])[:6]
    audit = dict(binding, totals=totals, pedestrian=metrics[119]["pedestrian"],
                 peak_support_fraction=max(r["support_pixels"] for r in metrics)/(W*H),
                 top_edge_p95=worst(lambda r:(r["edge_added_contrast"] or {}).get("p95")),
                 top_weight_jump_p95=worst(lambda r:(r.get("transition",{}).get("change_from_weight") or {}).get("p95")),
                 semantics="Keep RGB wherever weight=0. ReCam RGB wherever weight=255. Other weights blend in RGB8.",
                 limits="Owner support and changes derive from same-raw geometry and condition. "
                        "Checks bound compositing leakage; residual artifacts inside ReCam are not classified.",
                 rows=metrics)
    write(dest / "audit.json", audit)
    write(dest / "complete.json", dict(binding, audit_sha256=sha(dest / "audit.json"), rows=rows))
    print(json.dumps(dict(destination=str(dest), totals=totals, pedestrian=audit["pedestrian"],
                          sha256=sha(dest / "complete.json"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("case", choices=list(CASES))
    a = p.parse_args()
    run(a.root.resolve(strict=True), a.case)
