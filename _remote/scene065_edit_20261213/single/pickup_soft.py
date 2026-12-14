"""Same-exposure, a20-only appearance probe above the slowed a9 roof.

python -Bu single/pickup_soft.py single/r2 single/r2/pickup_soft --probe
python -Bu single/pickup_soft.py single/r2 single/r2/pickup_soft_all
Never writes to the unmodified input, protected result, ownership or donor.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OLD = Path("/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211/diagnostics/temporal_auto_20261212/merged")
PIN = "0ccd0beda1e8945e3a1cd74e5d8afddf86f9075ec554510b4ba1b9b009f9d362"
MODEL = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
PROBE = [0,30,50,70,92,99,103,110,119,130,150,180,198]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, obj):
    raw = (json.dumps(obj, allow_nan=False, separators=(",", ":"))+"\n").encode()
    if p.exists():
        require(p.read_bytes() == raw, f"Different experiment already stored in {p}")
    else:
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(p)


def pixels(path, expected, mask=False):
    require(sha(path) == expected, f"Changed input {path}")
    with Image.open(path) as im:
        require(im.mode == ("L" if mask else "RGB") and im.format == "PNG" and
                im.size == ((480,320) if mask else (832,480)), f"Bad canvas {path}")
        if mask:
            im = im.resize((832,555), Image.Resampling.NEAREST).crop((0,38,832,518))
        return np.array(im)


def put(path, a):
    if not path.exists():
        tmp = path.with_suffix(".tmp.png")
        Image.fromarray(a).save(tmp, compress_level=2)
        tmp.replace(path)
    with Image.open(path) as im:
        require(np.array_equal(np.asarray(im), a), f"Conflicting output {path}")
    return sha(path)


def smooth(x):
    a = np.clip(x, 0, 1)
    return a*a*(3-2*a)


def gray(im):
    return cv2.cvtColor(im.astype("float32"), cv2.COLOR_RGB2GRAY)


def box(m):
    n, _, bb, _ = cv2.connectedComponentsWithStats(m.astype("uint8"))
    if n <= 1:
        return None
    return [int(v) for v in bb[1+np.argmax(bb[1:, 4])]]


def diagnostics(rgb, region):
    y = gray(rgb)
    r = y[region]
    if not len(r):
        return dict(bright=0, dark=0, mean=None, variation=0., stripe_p95=None)
    # Vertical second difference captures thin horizontal discontinuities.
    curvature = np.abs(y[1:-1] - (y[:-2]+y[2:])*.5)
    inside = region[1:-1] & region[:-2] & region[2:]
    return dict(bright=int((r > 110).sum()), dark=int((r < 10).sum()),
                mean=round(float(r.mean()), 3),
                variation=round(float(np.abs(y-cv2.GaussianBlur(y, (9,9), 1.5))[region].sum()), 3),
                stripe_p95=round(float(np.percentile(curvature[inside], 95)), 3) if inside.any() else None)


def correct(frame, donor, orig, now):
    active = (orig == 10) & (now == 21)
    empty = np.zeros_like(active)
    info = dict(area=int(active.sum()))

    def skip(reason):
        return frame.copy(), np.zeros_like(orig), dict(info, action=reason, changed=0,
                  before=diagnostics(frame, empty), after=diagnostics(frame, empty))

    bb = box(now == 21)
    if not bb or active.sum() < 12:
        return skip("no_supported_reveal")
    left, y0, width, _, _ = bb
    # Use a robust roof horizon, not the first few stray raster labels.
    center = slice(left+width//4, left+3*width//4)
    def horizon(m):
        ys = np.flatnonzero((m[:, center] == 10).mean(axis=1) >= .45)
        return int(ys[0]) if len(ys) else None
    lo, hi = horizon(orig), horizon(now)
    if lo is None or hi is None or hi-lo < 3 or hi-lo > .30*width or lo < y0+6:
        return skip("insufficient_roof_separation")
    y, x = np.ogrid[:frame.shape[0], :frame.shape[1]]
    strip = (y >= lo-2) & (y < hi) & (x >= left-3) & (x < left+width+5)
    seed = active & strip
    if seed.sum() < .25 * width * (hi-lo):
        return skip("thin_reveal")
    # Derive colour from this same pickup, same raw. This band is higher
    # than the disappearing roof and avoids both rear lamps and sky.
    stable = (orig == 21) & (now == 21)
    strip_center = (x > left + .15*width) & (x < left + .85*width)
    calibration = stable & strip_center & (y >= lo-max(6, int(.12*width))) & (y < lo-1)
    fy, dy = gray(frame), gray(donor)
    calibration &= (fy > 9) & (fy < 85) & (dy > 8) & (dy < 90)
    if calibration.sum() < 30:
        return skip("no_pickup_reference")
    reference = np.median(frame[calibration].astype("float32"), axis=0)
    baseline = float(np.median(fy[calibration]))
    old_y = float(np.median(dy[calibration]))
    # Only bridge local raster gaps immediately surrounded by revealed a20.
    # No other owner is admitted. Current a9, including its entire roof, is locked.
    distance = cv2.distanceTransform((~seed).astype("uint8"), cv2.DIST_L2, 5)
    allowed = strip & ((orig == 10) | (orig == 21) | (orig == 0)) & ((now == 21) | (now == 0))
    allowed &= distance < 4.5
    region = allowed & (distance < 3) & (x >= left+4) & (x < left+width-4)
    # Retain donor shading but avoid importing the unnaturally black gap under
    # the old vehicle. No rescaled donor silhouette or neighbouring frame.
    blur = cv2.GaussianBlur(donor.astype("float32"), (5,5), .85)
    shade = gray(blur)
    target_y = np.clip(baseline + .54*(shade-old_y), max(15., .60*baseline), 1.45*baseline)
    chroma = reference - baseline
    target = target_y[..., None] + .8*chroma + .2*(blur-shade[..., None])
    # A white/blue copy of the old roof is brighter than both the reference
    # and this same-frame pickup. Leave actual rear light and normal paint intact.
    r, g, b = cv2.split(frame.astype("float32"))
    nonlamp = (r < g+12) & (r < b+8)
    excess = fy - np.maximum(target_y, dy)
    amount = smooth((excess-7)/29) * smooth((fy-baseline-4)/25)
    donor_gate = cv2.GaussianBlur(smooth((82-dy)/38), (9,5), 1.45, sigmaY=.8)
    amount *= donor_gate * nonlamp
    spatial = smooth((4.5-distance)/2.8) * smooth((y-lo+2)/2.5)
    spatial *= smooth((hi-y)/1.1)
    spatial *= smooth((x-left+3)/6) * smooth((left+width+5-x)/7)
    confidence = smooth((hi-lo-2)/5)
    # Smooth low-confidence edges without ever unmasking an a9 pixel.
    alpha = (amount*spatial).astype("float32")
    soft = cv2.GaussianBlur(alpha, (7,3), 1.05, sigmaY=.48)
    alpha = np.minimum(alpha, .2*alpha + .8*soft)
    weight = np.rint(255*alpha*confidence*allowed).astype("uint8")
    result = frame.copy()
    changed = weight > 0
    factor = weight[changed, None].astype("float32") / 255
    result[changed] = np.clip(np.rint(frame[changed]*(1-factor)+target[changed]*factor), 0, 255)
    actual = np.any(result != frame, axis=2)
    require(not (actual & (~allowed | (now == 10))).any(), "Modified a protected owner or roof")
    require(not np.any((gray(result) < 10) & actual), "Introduced crushed blacks")
    require(np.array_equal(result[hi:], frame[hi:]), "Modified lower roof")
    info.update(action="limited_color", original_roof_y=lo, roof_y=hi, support=int(allowed.sum()),
                reference_n=int(calibration.sum()), reference_y=round(baseline, 3),
                changed=int(actual.sum()), raster_gap_changed=int((actual & ~active).sum()),
                stable_pickup_edge_changed=int((actual & stable).sum()),
                current_roof_changed=0, other_actors_changed=0, outside_changed=0,
                before=diagnostics(frame, region), after=diagnostics(result, region))
    return result, weight, info


def run(root, out, probe=False, picks=None, count=199, masks=False):
    cv2.setNumThreads(1)
    marker = OLD / "complete.json"
    require(sha(marker) == PIN, "Changed a9-removal source")
    src = root / "native/a9_speed/front"
    previous = root / f"preserve/a9_speed/{count}/complete.json"
    ref, edited, series = read(marker), read(previous), read(src / "complete.json")
    require(ref["checkpoint_sha256"] == edited["checkpoint"] == series["checkpoint"] == MODEL
            and ref["route"] == "delete_a9_qwen" and ref["steps"] == 50 and ref["physical_offset_m"] == 0
            and series["case"] == edited["case"] == "a9_speed"
            and series["camera"] == edited["camera"] == "front" and edited["method"] == "protected"
            and len(edited["rows"]) == count and len(series["rows"]) == len(ref["rows"]) == 199,
            "Unexpected input")
    ids = sorted(set(picks)) if picks else [i for i in PROBE if i < count] if probe else list(range(count))
    require(ids and min(ids) >= 0 and max(ids) < count, "Invalid raw")
    out.mkdir(exist_ok=True, parents=True)
    binding = dict(checkpoint=MODEL, method="pickup_soft", case="a9_speed", camera="front",
                   donor=PIN, prior=sha(previous), native=sha(src / "complete.json"),
                   code=sha(Path(__file__)), probe=bool(probe or picks), raw=ids)
    save(out / "binding.json", binding)
    previous_pixel = None
    rows = []
    for i in ids:
        a, e, s = (item["rows"][i] for item in (ref, edited, series))
        require(a["raw"] == e["raw"] == s["raw"] == i and s["edit"]["actor"] == "a9"
                and "move" in s["edit"] and s["gold_error"] == 0, f"Wrong raw {i}")
        frame = pixels(e["path"], e["sha256"])
        donor = pixels(a["path"], a["sha256"])
        def owner(name):
            return pixels(src / f"raw{i:03d}" / name, s["files"][name], True)
        result, weight, row = correct(frame, donor, owner("base_owner.png"), owner("owner.png"))
        if not any(s["edit"]["move"]):
            require(np.array_equal(frame, result), "Identity affected")
        if previous_pixel is not None:
            prev_i, prior, corrected, old = previous_pixel
            band = (weight > 0) | (old > 0)
            if band.any():
                before = cv2.absdiff(frame, prior)[band]
                after = cv2.absdiff(result, corrected)[band]
                row["temporal"] = dict(previous_raw=prev_i, consecutive=i == prev_i+1,
                                       n=int(band.sum()), before_mae=round(float(before.mean()), 3),
                                       after_mae=round(float(after.mean()), 3),
                                       extra=round(float(after.mean()-before.mean()), 3))
        previous_pixel = (i, frame, result, weight)
        dest = out / f"raw{i:03d}.png"
        row.update(raw=i, path=str(dest), sha256=put(dest, result))
        if masks:
            row["weight_sha256"] = put(out / f"raw{i:03d}_weight.png", weight)
        rows.append(row)
    summary = {k:{m:round(sum(r[k][m] for r in rows), 3) for m in ("variation","bright","dark")}
               for k in ("before", "after")}
    jumps = [(r["raw"], r["temporal"]["extra"]) for r in rows if r.get("temporal",{}).get("consecutive")]
    summary.update(frames_changed=sum(bool(r["changed"]) for r in rows),
                   changed=sum(r["changed"] for r in rows),
                   gap_changes=sum(r.get("raster_gap_changed", 0) for r in rows),
                   current_roof_changed=0, outside_changed=0,
                   worst_extra_mae=sorted(jumps, key=lambda z:-z[1])[:5])
    doc = dict(binding, summary=summary, rows=rows)
    save(out / "complete.json", doc)
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    choose = p.add_mutually_exclusive_group()
    choose.add_argument("--probe", action="store_true")
    choose.add_argument("--raw", type=int, nargs="+")
    p.add_argument("--count", choices=[121,199], type=int, default=199)
    p.add_argument("--masks", action="store_true")
    a = p.parse_args()
    run(a.root.resolve(), a.out.resolve(), a.probe, a.raw, a.count, a.masks)
