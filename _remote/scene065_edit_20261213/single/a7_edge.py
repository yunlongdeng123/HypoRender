"""Independent, same-time a7 deletion edge candidate.

python -Bu single/a7_edge.py single/r2 --count 121
python -Bu single/a7_edge.py single/r2 --count 199

No compositing across timestamps. First restore only an a2 edge from the same
raw full ReCam image. Then suppress a narrow contact artifact near a13, using
only same-row neighbouring a13 and ground colours. A separate report records
the two operations. Input frames, masks and instance labels stay unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


KEEP = Path("/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211/recam/merged/keep/CAM_FRONT")
SHA = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
HERE = Path(__file__).resolve().parent


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, doc):
    data = (json.dumps(doc, allow_nan=False, separators=(",", ":"))+"\n").encode()
    if path.is_file():
        check(path.read_bytes() == data, f"Use a fresh output directory {path}")
    else:
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)


def load(path, digest, mode="RGB", owner=False):
    check(sha(path) == digest, f"Source changed {path}")
    with Image.open(path) as im:
        check(im.format == "PNG" and im.size == ((480,320) if owner else (832,480)) and im.mode == mode,
              f"Unexpected image {path}")
        if owner:
            im = im.resize((832,555), Image.Resampling.NEAREST).crop((0,38,832,518))
        return np.array(im)


def save(path, image):
    if not path.exists():
        tmp = path.with_suffix(".tmp.png")
        Image.fromarray(image).save(tmp, compress_level=2)
        tmp.replace(path)
    h = sha(path)
    check(np.array_equal(load(path, h, "L" if image.ndim == 2 else "RGB"), image), "Wrong output PNG")
    return h


def smooth(value):
    z = np.clip(value, 0., 1.)
    return z*z*(3-2*z)


def gray(im):
    return cv2.cvtColor(im.astype("float32"), cv2.COLOR_RGB2GRAY)


def distance(mask):
    if not mask.any():
        return np.full(mask.shape, 10000., np.float32)
    return cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)


def paint(result, weight, target):
    active = weight > 0
    a = weight[active, None]
    result[active] = np.clip(np.rint(result[active]*(1-a)+target[active]*a), 0, 255)


def sedan(frame, direct, before, after, mask):
    """The keep pickup edge can protrude 1-2 pixels into stable a2 ownership."""
    reveal = (before == 8) & (after == 3)
    dist = distance(reveal)
    body = (before == 3) & (after == 3) & (mask == 0) & (dist <= 5)
    fringe = (before == 0) & (after == 0) & (dist <= 3) & (distance(after == 3) <= 3)
    support = body | fringe
    high = gray(frame) - gray(direct)
    # Include raster gaps along the a2 edge. Require a discrepancy at the occlusion boundary;
    # thresholding decides its extent, not a new foreground silhouette.
    evidence = support & (dist <= 2.8) & (high > 16)
    near = distance(evidence)
    weight = (support * smooth((5.-dist)/2.5) * smooth((6.-near)/3.)).astype("float32")
    weight[fringe] *= smooth((high[fringe]-8.)/16.)
    result = frame.copy()
    paint(result, weight, direct)
    zone = support & (dist <= 2.8)
    def stats(im):
        contrast = gray(im)-gray(direct)
        return dict(bright=int((zone & (contrast > 35)).sum()),
                    excess=round(float(np.maximum(0, contrast[zone]-12).sum()), 2))
    info = dict(edge_pixels=int(zone.sum()), anchors=int(evidence.sum()),
                changed=int(np.any(result != frame, axis=2).sum()), before=stats(frame), after=stats(result))
    return result, weight, info


def contact(frame, before, after, mask):
    """Detect a narrow bright vertical streak at a13's lower newly visible edge.

    The hanging part can be present in the original ReCam output. Reject
    weak or broad peaks. Use a local same-row colour estimate rather than
    importing unrelated pixels or changing geometry.
    """
    zero = np.zeros(mask.shape, "float32")
    def skip(reason):
        return frame.copy(), zero, dict(state=reason, changed=0)
    a13 = after == 14
    n, cc, bb, _ = cv2.connectedComponentsWithStats(a13.astype("uint8"))
    if n < 2:
        return skip("not_visible")
    label = int(np.argmax(bb[1:,4]))+1
    x0, y0, w, h, _ = map(int, bb[label])
    if min(w,h) < 26 or x0 < 10 or x0+w+10 >= frame.shape[1]:
        return skip("insufficient_resolution")
    body = cc == label
    new = body & (before == 8)
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    lower = ((x >= x0+.23*w) & (x < x0+.63*w) &
             (y >= y0+.67*h) & (y < y0+.93*h))
    focus = new & lower
    if focus.sum() < 18:
        return skip("no_new_surface")
    luma = gray(frame)
    stride = int(np.clip(round(w*.05), 3, 6))
    def side(a, delta):
        return np.roll(a, delta, axis=1)
    # Require contrast to BOTH shoulders. Uniform edges and road markings do not pass.
    def ridge(a):
        return a-np.maximum(side(a, stride), side(a, -stride))
    bright = ridge(luma)
    score = np.sum(smooth((bright-8.)/28.)*focus, axis=0)
    peak = int(score.argmax())
    strength = float(score[peak])/(.26*h)
    if strength <= .25:
        return skip("weak_line")
    local = np.arange(len(score))
    weights = score**2 * (np.abs(local-peak) <= stride)
    center = float(np.sum(local*weights)/weights.sum())
    width = float(np.sqrt(np.sum(((local-center)**2)*weights)/weights.sum()))
    if width > 2:
        return skip("broad_feature")
    scale = float(smooth((strength-.25)/.27))
    # Estimate the tip separately. It may lean by a few pixels on the ground.
    road = (after == 0) & (before == 8)
    ground = road & (y >= y0+.98*h) & (y < y0+1.12*h) & (np.abs(x-center) <= stride)
    contrast = ridge(-luma)
    tip_score = np.sum(smooth((contrast-6.)/25.)*ground, axis=0)
    tip = float((tip_score @ local + 1.5*center)/(tip_score.sum() + 1.5))
    anchor = center + (tip-center)*smooth((y - (y0+.94*h))/(.09*h))
    radius = np.abs(x-anchor)
    near = distance(new)
    # Allow the tip to cross onto the adjacent road shoulder already
    # blended by preserve. Never change another actor's raster, even if tiny.
    apron = (before == 0) & (after == 0) & (distance(road) <= 3) & (y >= y0+.96*h)
    permitted = ((((after == 14) | (after == 0)) & (before == 8)) | apron) & (mask > 0) & (near <= 11)
    shape = smooth((y-(y0+.58*h))/(.11*h)) * smooth(((y0+1.14*h)-y)/(.05*h))
    alpha = permitted * scale * shape * smooth((stride+.2-radius)/max(1., stride-1.8))
    # Anchor to same-row observations around both sides of the detected
    # column. Limit donors to the pickup's newly exposed road or this a13.
    target = frame.copy()
    yy, xx = np.where(alpha > 0)
    if not len(yy):
        return skip("empty_local_support")
    ref = np.rint(anchor[yy,0]).astype(int)
    donor = ((after == 14) & ((before == 8) | (before == 14))) | ((after == 0) & ((before == 0) | (before == 8)))
    offsets = np.array([-stride-2, -stride-1, -stride, stride, stride+1, stride+2])
    samples = ref[:,None] + offsets
    valid = donor[yy[:,None], samples]
    values = frame[yy[:,None], samples].astype("float32")
    count = valid.sum(axis=1)
    # A real car/ground transition can cut across the column. Preserve
    # its slope by interpolating the two flanks, not blurring across rows.
    def mean(sl):
        weights = valid[:,sl,None]
        return (values[:,sl]*weights).sum(axis=1) / np.maximum(1, weights.sum(axis=1))
    left, right = mean(slice(0,3)), mean(slice(3,6))
    both = valid[:,:3].any(1) & valid[:,3:].any(1) & (count >= 4)
    mix = np.clip(.5 + .5*(xx-ref)/(stride+1), 0, 1)[:,None]
    predicted = (1.-mix)*left + mix*right
    target[yy,xx] = np.rint(predicted).astype("uint8")
    alpha[yy,xx] *= both
    result = frame.copy()
    paint(result, alpha, target)
    changed = np.any(result != frame, axis=2)
    check(not np.any(changed & ~permitted), "Contact spill")
    def stats(rgb):
        light = gray(rgb)
        main = np.maximum(ridge(light)[focus & (radius < 3)]-8, 0)
        dark = np.maximum(ridge(-light)[ground]-6, 0)
        return dict(vertical_excess=round(float(main.sum()), 2),
                    hanging_excess=round(float(dark.sum()), 2))
    info = dict(state="limited", center=round(center, 2), tip=round(tip, 2), strength=round(strength, 3),
                changed=int(changed.sum()), a13=int((changed & a13).sum()), road=int((changed & road).sum()),
                shoulder=int((changed & apron).sum()),
                before=stats(frame), after=stats(result))
    return result, alpha.astype("float32"), info


def correct(frame, direct, before, after, mask, sedan_only=False):
    check(not (after == 8).any(), "Unexpected retained a7")
    out, w1, a2 = sedan(frame, direct, before, after, mask)
    if not sedan_only:
        out, w2, a13 = contact(out, before, after, mask)
    else:
        w2, a13 = np.zeros_like(w1), dict(state="disabled", changed=0)
    changed = np.any(out != frame, axis=2)
    stable_a2 = (before == 3) & (after == 3) & (mask == 0)
    stable_a2 |= (before == 0) & (after == 0) & (distance((before == 8)&(after == 3)) <= 3)
    support = stable_a2 | ((before == 8) & ((after == 14) | (after == 0)) & (mask > 0))
    support |= (before == 0) & (after == 0) & (mask > 0) & (distance((before == 8)&(after == 0)) <= 3)
    check(not np.any(changed & ~support) and not np.any((w1 > 0) & (w2 > 0)), "Unrelated owner changed")
    check(int(changed.sum()) == a2["changed"]+a13["changed"], "Edit accounting")
    check(changed.sum() < changed.size*.015, "Unexpectedly broad edge repair")
    return out, np.rint(255*np.maximum(w1,w2)).astype("uint8"), dict(
        a2=a2, a13=a13, changed=int(changed.sum()), unexpected_changes=0)


def run(root, out, count, picks=None, masks=False, sedan_only=False):
    cv2.setNumThreads(1)
    folder = root / "native/a7_delete/front"
    source = root / f"preserve/a7_delete/{count}"
    paths = dict(native=folder/"complete.json", protected=source/"complete.json",
                 recam=root/"outputs/a7_delete/recam/front/complete.json", keep=KEEP/"complete.json")
    docs = {name:read(p) for name,p in paths.items()}
    original = docs["protected"]
    check(original["method"] == "protected" and docs["recam"]["method"] == "recam" and
          docs["recam"]["input_method"] == "candidate", "Wrong original stage")
    for name in ("native","protected","recam"):
        doc = docs[name]
        check(doc["case"] == "a7_delete" and doc["camera"] == "front" and doc["checkpoint"] == SHA,
              f"Wrong input {name}")
    keep = docs["keep"]
    check(keep["route"] == "keep" and keep["checkpoint_sha256"] == SHA and keep["camera"] == "CAM_FRONT",
          "Wrong baseline")
    check(original["source"]["native"] == sha(paths["native"]) and
          original["source"]["keep"] == sha(paths["keep"]) and original["frames"] == count,
          "Changed pre-composite assets")
    if len(docs["recam"]["rows"]) != count:
        # The active front manifest may already have graduated from 121 to 199.
        # Recover its first 121-frame donor only from the bound formal receipt.
        check(count == 121 and len(docs["recam"]["rows"]) == 199, "Window mismatch")
        w = root / "recam/a7_delete/front/candidate/0/formal/complete.json"
        check(sha(w) == docs["recam"]["windows"][0]["complete"], "Changed first window")
        formal = read(w)
        check(formal["phase"] == "formal" and len(formal["frames"]) == count and
              all(r["key"] == f"raw{i:03d}" for i,r in enumerate(formal["frames"])), "Wrong first window")
        records = [dict(r,raw=i) for i,r in enumerate(formal["frames"])]
        paths["first_window"] = w
    else:
        check(sha(paths["recam"]) == original["source"]["recam"], "Different raw ReCam stream")
        records = docs["recam"]["rows"]
    ids = sorted(set(picks)) if picks else list(range(count))
    check(ids and min(ids) >= 0 and max(ids) < count, "Wrong raw range")
    check(out not in (folder, source, paths["recam"].parent, KEEP), "Separate output required")
    out.mkdir(parents=True, exist_ok=True)
    binding = dict(checkpoint=SHA, case="a7_delete", camera="front", method="a7_edge",
                   frames=len(ids), input_frames=count, source={k:sha(v) for k,v in paths.items()},
                   code_sha256=sha(Path(__file__)), sedan_only=sedan_only, probe=bool(picks))
    write(out/"binding.json", binding)
    previous = None
    rows, evidence = [], []
    for i in ids:
        s, a, r, b = (docs["native"]["rows"][i], original["rows"][i], records[i], keep["rows"][i])
        check(s["raw"] == a["raw"] == r["raw"] == b["raw"] == i and s["gold_error"] == 0 and
              s["edit"] == dict(actor="a7", remove=True), f"Wrong intervention raw{i}")
        def owner(name):
            return load(folder / f"raw{i:03d}" / name, s["files"][name], "L", True)
        before, after = owner("base_owner.png"), owner("owner.png")
        frame = load(a["path"], a["sha256"])
        mask = load(a["mask_path"], a["mask_sha256"], "L")
        direct = load(r["path"], r["sha256"])
        original_rgb = load(b["frame_path"], b["frame_sha256"])
        w = mask.astype(np.uint16)[...,None]
        check(np.array_equal(frame, ((direct*w + original_rgb*(255-w) + 127)//255).astype(np.uint8)),
              "Cannot reproduce protected pixels")
        result, weight, rec = correct(frame, direct, before, after, mask, sedan_only)
        rec["raw"] = i
        if i in (103,119):
            x0,y0,x1,y1 = (221,275,267,332) if i == 119 else (147,266,201,332)
            check(np.array_equal(result[y0:y1,x0:x1], frame[y0:y1,x0:x1]), "Pedestrian region changed")
            rec["unchanged_pedestrian_xyxy"] = [x0,y0,x1,y1]
        if previous:
            j, old, prior, prev_weight = previous
            band = (weight > 0) | (prev_weight > 0)
            if band.any() and i == j+1:
                ref_delta = float(cv2.absdiff(frame, old)[band].mean())
                new_delta = float(cv2.absdiff(result, prior)[band].mean())
                rec["temporal"] = dict(pixels=int(band.sum()), before=round(ref_delta,3),
                                       after=round(new_delta,3), extra=round(new_delta-ref_delta,3))
        previous = i, frame, result, weight
        target = out/f"raw{i:03d}.png"
        rows.append(dict(raw=i, path=str(target), sha256=save(target, result)))
        if masks:
            rec["weight_sha256"] = save(out/f"raw{i:03d}_weight.png", weight)
        evidence.append(rec)
    summary = dict(changed_frames=sum(bool(r["changed"]) for r in evidence), unexpected_changes=0)
    for name in ("a2","a13"):
        summary[name] = dict(changed=sum(r[name]["changed"] for r in evidence),
                             active_frames=sum(bool(r[name]["changed"]) for r in evidence))
        for side in ("before","after"):
            keys = ("bright","excess") if name == "a2" else ("vertical_excess","hanging_excess")
            summary[name][side] = {key:round(sum(r[name].get(side,{}).get(key,0) for r in evidence),2)
                                   for key in keys}
    jumps = [(r["raw"],r["temporal"]["extra"]) for r in evidence if "temporal" in r]
    summary["highest_extra_mae"] = sorted(jumps,key=lambda item:-item[1])[:5]
    write(out/"audit.json", dict(binding, summary=summary, rows=evidence,
          scope="a2 stable edge within 5 px and adjoining static raster gaps within 3 px; a13 lower seam and adjacent vacated road",
          metrics="a2 excess vs same raw full ReCam; a13 narrow contrast vs same-row sides"))
    write(out/"complete.json", dict(binding, rows=rows, summary=summary, audit_sha256=sha(out/"audit.json")))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--count", type=int, choices=(121,199), default=199)
    p.add_argument("--raw", nargs="+", type=int)
    p.add_argument("--masks", action="store_true")
    p.add_argument("--sedan-only", action="store_true")
    a = p.parse_args()
    directory = a.out or a.root/f"preserve/a7_delete/{a.count}/a7_edge_v3"
    run(a.root.resolve(), directory.resolve(), a.count, a.raw, a.masks, a.sedan_only)
