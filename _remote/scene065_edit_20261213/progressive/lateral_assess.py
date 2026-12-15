"""CPU-only, left-front raw054..059 pole audit for scene-065 right025.

Run in metric/progressive with the drivingeditor Python and CUDA_VISIBLE_DEVICES=.
  python -B lateral_assess.py --out pole_control01
  python -B lateral_assess.py --out pole_test01 \
    --method actual=lateral_actual01/right025/front_left/0/formal/complete.json \
    --method surface=lateral_surface02/right025/front_left/0/formal/complete.json
May also pass a camera-specific verified frame manifest (rows with raw/path/sha256)
for a preprocessing or postprocessing method. Each output directory must be new.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw


CASE, CAM = "right025", "front_left"
# One broad search strip shared by all methods. Both logged and shifted poles
# fit with room on either side. No temporal tracing across frames.
ROI = {54:410, 55:355, 56:295, 57:229, 58:155, 59:74}
Y0, Y1 = 8, 450  # exclude the visible foot at raw054 and the image border
Y = np.arange(Y0, Y1)
FIRST = ("photo", "native0", "keep", "target", "control")


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def rnd(v):
    return round(float(v), 4) if np.isfinite(v) else None


def tracks(image, x0):
    """Subpixel half-contrast edges, without rowwise smoothing across a step."""
    r, g, b = image[Y, x0-64:x0+64].astype(np.float32).transpose(2, 0, 1)
    # Blue sky can be bright in grayscale. The red channel has high contrast
    # on the neutral pole both above and below the horizon.
    profile = cv2.GaussianBlur(.9*r+.3*g-.2*b, (5, 3), .85)
    x = np.arange(24, 104)
    # Bright ridge with bilateral support. Flanks are sampled separately to
    # allow a background edge running behind the shaft.
    flank = lambda s: sum(profile[:, x+s*t] for t in (18, 20, 22, 24)) / 4
    l, h = flank(-1), flank(1)
    p = profile[:, x]
    score = p - np.maximum(l, h)
    j = np.argmax(score, axis=1)
    y = np.arange(len(j))
    # Reacquire independently per image, never from the native target x.
    # The bright cabinet crossing the shaft can otherwise steal a few rows.
    # Restrict peak candidates to a full shaft width either side of the
    # persistent ridge. Weak rows still fail contrast and remain missing.
    confident = (p[y,j] >= 124) & (score[y,j] >= 18)
    if confident.sum() >= 40:
        xref = np.median(x[j[confident]])
        j = np.argmax(np.where(abs(x-xref) <= 18, score, -np.inf), axis=1)
    mid = x[j]
    peak = p[y, j]
    support = (peak >= 124) & (score[y, j] >= 18)
    def side(sign, bg):
        indices = mid[:, None] + sign*np.arange(25)
        line = profile[y[:, None], indices]
        threshold = .5*(peak + bg[y, j])
        i = np.argmax(line < threshold[:, None], axis=1)
        a, b = line[y, i-1], line[y, i]
        delta = (a-threshold)/np.maximum(.001, a-b)
        pos = mid + sign*(i-1+delta)
        return pos, (i > 0)
    left, vl = side(-1, l)
    right, vr = side(1, h)
    width = right-left
    valid = support & vl & vr & (width >= 5) & (width <= 39)
    if confident.sum() >= 40:
        valid &= abs((left+right)/2 - xref) <= 23
    centre = (left+right)/2 + x0-64
    centre[~valid] = width[~valid] = np.nan
    return centre, width


def window(a, n=7):
    """Median with a majority of independently detected shaft rows."""
    data = np.lib.stride_tricks.sliding_window_view(a, n)
    valid = np.isfinite(data).sum(1) > n//2
    out = np.full(len(data), np.nan)
    out[valid] = np.nanmedian(data[valid], axis=1)
    return out


def largest(a, y):
    if not np.isfinite(a).any():
        return None, None
    j = np.nanargmax(abs(a))
    return rnd(abs(a[j])), int(y[j])


def morphology(t):
    x, w = t
    ok = np.isfinite(x)
    d = np.diff(np.r_[False, ~ok, False].astype(int))
    start, end = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    gaps = [[int(a+Y0), int(b+Y0-1)] for a,b in zip(start, end) if b-a >= 5]
    data = dict(valid_rows=int(ok.sum()), coverage=rnd(ok.mean()), gaps_y=gaps,
                gap_px=int(np.max(end-start, initial=0)), reliable=bool(ok.mean() >= .7),
                x_px=None, width_px=None, width_spread_px=None, tilt_px=None, p95_px=None,
                step_px=None, step_y=None, kink_px=None, kink_y=None,
                width_step_px=None, width_step_y=None)
    if ok.sum() < 40:
        return data
    # Robust global centreline for tilt only. Local changes are measured on
    # independent row bands, with gaps left missing rather than interpolated.
    line = np.polyfit(Y[ok], x[ok], 1)
    for _ in range(3):
        e = abs(np.polyval(line, Y[ok]) - x[ok])
        line = np.polyfit(Y[ok], x[ok], 1, w=1/np.maximum(1., e))
    residual = x-np.polyval(line, Y)
    m = window(residual)
    width = window(w)
    step, sy = largest(m[10:]-m[:-10], Y[8:-8])
    ws, wy = largest(width[10:]-width[:-10], Y[8:-8])
    kink, ky = largest(m[22:-22]-.5*(m[:-44]+m[44:]), Y[25:-25])
    data.update(x_px=rnd(np.polyval(line, 240)), width_px=rnd(np.nanmedian(w)),
                width_spread_px=rnd(np.diff(np.nanpercentile(w,[10,90]))[0]),
                tilt_px=rnd(line[0]*len(Y)), p95_px=rnd(np.nanpercentile(abs(residual),95)),
                step_px=step, step_y=sy, width_step_px=ws, width_step_y=wy, kink_px=kink, kink_y=ky)
    return data


def compare(series, name):
    x, w = series[name]
    src = series["native0"][0]
    target, tw = series["target"]
    keep = series["keep"][0]
    photo, pw = series["photo"]
    control = series["control"][0]
    ok = np.isfinite(x+src+target+keep+photo+control) & (abs(target-src) >= 4)
    denom = np.where(ok, target-src, np.nan)
    fields = dict(native_shift_px=target-src, shift_keep_px=x-keep, shift_photo_px=x-photo,
                  retention=(x-keep)/denom, retention_photo=(x-photo)/denom, target_mae_px=abs(x-target),
                  shift_target_px=x-target, shift_control_px=x-control,
                  keep_mae_px=abs(x-keep), control_mae_px=abs(x-control),
                  width_photo_delta_px=w-pw, width_target_delta_px=w-tw,
                  width_photo_mae_px=abs(w-pw), width_target_mae_px=abs(w-tw))
    return dict(common_rows=int(ok.sum()), reliable=bool(ok.mean() >= .7),
                **{k:rnd(np.median(v[ok])) if ok.sum() >= 40 else None for k,v in fields.items()})


def formal(path, d):
    from lateral_eval import read, sha, MODEL
    ident = d["identity"]
    require(d["phase"] == "formal" and ident["case"] == CASE and ident["camera"] == CAM and
            ident["checkpoint_sha256"] == MODEL and ident["raw_start"] == ident["seed"] == 0
            and ident["steps"] == d["finite_model_outputs"] == 50 and len(d["frames"]) == 121
            and d["real_cuda_sampling_seconds"] > 0, "Expected formal first window")
    pair = read(d["pair_path"], ident["pair_sha256"])
    require(pair["case"] == CASE and pair["camera"] == CAM and pair["raw_start"] == 0
            and pair["checkpoint_sha256"] == MODEL and len(pair["rows"]) == 121,
            "Wrong formal inputs")
    for j,(r,q) in enumerate(zip(d["frames"], pair["rows"])):
        require(r["step"] == r["index"] == q["raw"] == j and r["key"] == f"raw{j:03d}" and
                q["camera"] == CAM and abs(q["timestamp_s"]-j/10) < 1e-8, "Retimed output")
    return {i:d["frames"][i] for i in ROI}, dict(kind="formal", sha256=sha(path), steps=50,
            route=ident["route"], pair_sha256=ident["pair_sha256"], offset_m=ident["offset_m"],
            inputs={i:{k:pair["rows"][i][k]["rgb_sha256"] for k in ("source","condition")} for i in ROI})


def load_method(path):
    from lateral_eval import read, sha, MODEL
    d = read(path)
    if "identity" in d:
        return formal(path, d)
    require(d["camera"] == CAM and d["case"] == CASE and d["checkpoint"] == MODEL
            and d.get("verified") is True, "Unverified alternate manifest")
    rows = {r["raw"]:r for r in d["rows"]}
    require(len(rows) == len(d["rows"]) and ROI.keys() <= rows.keys(), "Missing or repeated raw")
    return rows, dict(kind="frame_manifest", sha256=sha(path), route=d.get("method"))


def pixels(item):
    from lateral_eval import sha, processed
    require(sha(item["path"]) == item["sha256"], "Changed image")
    with Image.open(item["path"]) as im:
        require(im.mode == "RGB" and im.size in ((832,480), (480,320)), "Wrong RGB canvas")
        rgb = np.asarray(im)
    if "rgb_sha256" in item:
        require(hashlib.sha256(rgb.tobytes()).hexdigest() == item["rgb_sha256"], "Wrong RGB digest")
    return rgb if rgb.shape[0] == 480 else processed(rgb)


def inputs(methods):
    from lateral_eval import HERE, MODEL, read, sha, baseline
    pair, ref, ref_sha = baseline(CAM, 0)
    root = HERE/"gpu_runs"/(CASE+"_full01")
    stream_path = root/"tri"/CAM/"stream.json"
    stream = read(stream_path)
    require(stream["verified"] and stream["case"] == CASE and stream["camera"] == CAM
            and stream["checkpoint"] == MODEL and stream["formal_steps"] == 100, "Control identity")
    win, = [w for w in stream["windows"] if w["start"] == 0]
    old, meta = formal(win["receipt"],read(win["receipt"],win["receipt_sha256"]))
    controls = read(win["pair"],win["pair_sha256"])
    require(meta["pair_sha256"] == win["pair_sha256"] and meta["offset_m"] == 0, "Control mismatch")
    info = dict(control=meta, keep=dict(sha256=ref_sha, pair_sha256=ref["identity"]["pair_sha256"]),
                stream_sha256=sha(stream_path), checkpoint=MODEL)
    for i in ROI:
        q, b = controls["rows"][i], pair["rows"][i]
        require(q["source"] == q["condition"] and q["raw"] == b["raw"] == ref["frames"][i]["raw"] == i
                and b["camera"] == "CAM_FRONT_LEFT" and ref["frames"][i]["donor_window"] == [0,120]
                and not ref["frames"][i]["copied_source"] and not ref["frames"][i]["copied_condition"],
                "Baseline mismatch")
    data = dict(photo={i:pair["rows"][i]["source"] for i in ROI},
                native0={i:pair["rows"][i]["condition"] for i in ROI},
                keep={i:ref["frames"][i] for i in ROI},
                target={i:controls["rows"][i]["condition"] for i in ROI}, control=old)
    for entry in methods:
        k, sep, p = entry.partition("=")
        require(sep and re.fullmatch("[A-Za-z0-9_-]{1,14}",k) and k not in info and k not in data,
                "Expected distinct short label=path")
        data[k], info[k] = load_method(Path(p))
    return data, info


def assess(out, methods):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    cv2.setNumThreads(1)
    from lateral_eval import sha
    data, info = inputs(methods)
    rows, widths, offsets = [], {}, {}
    sheet = Image.new("RGB", (len(data)*110, 3*512), (15, 22, 32))
    draw = ImageDraw.Draw(sheet)
    for i,x in ROI.items():
        images = {k:pixels(group[i]) for k,group in data.items()}
        t = {k:tracks(v,x) for k,v in images.items()}
        scores = {k:morphology(v) for k,v in t.items()}
        for j,(k,v) in enumerate(images.items()):
            scores[k]["sha256"] = data[k][i]["sha256"]
            if k not in ("photo", "native0", "keep"):
                scores[k]["comparison"] = compare(t,k)
            widths.setdefault(k, []).append(scores[k]["width_px"])
            ref = "native0" if k in ("photo", "native0", "keep") else "target"
            offsets.setdefault(k, []).append(rnd(np.nanmedian(t[k][0]-t[ref][0]))
                                               if np.isfinite(t[k][0]+t[ref][0]).sum() >= 40 else None)
            if i in (57,58,59):
                y = (57,58,59).index(i)*512
                draw.text((110*j+2,y+6),f"{i:03d} {k}",fill="white")
                sheet.paste(Image.fromarray(v[:,x-54:x+54]),(110*j,y+26))
        rows.append(dict(raw=i, roi_x=x, scores=scores))
    def steps(sequence):
        pairs = [(abs(a-b), j+55) for j,(a,b) in enumerate(zip(sequence, sequence[1:]))
                 if a is not None and b is not None]
        return dict(count=len(pairs), mean_px=rnd(np.mean([p[0] for p in pairs])) if pairs else None,
                    max_px=rnd(max(pairs)[0]) if pairs else None, raw=max(pairs)[1] if pairs else None)
    summary = {}
    for k in data:
        active = [r["scores"][k] for r in rows]
        def peak(field):
            values = [(s[field], r["raw"]) for r,s in zip(rows,active) if s[field] is not None]
            return dict(px=max(values)[0], raw=max(values)[1]) if values else None
        summary[k] = dict(coverage_min=min(r["coverage"] for r in active),
                          width_change=steps(widths[k]), centre_residual_change=steps(offsets[k]),
                          **{key:peak(key) for key in ("step_px","kink_px","width_step_px","gap_px")})
    out.mkdir(parents=True, exist_ok=False)
    sheet.save(out/"pole.png")
    result = dict(schema="scene065.lateral_shaft.v1", camera=CAM, case=CASE, code=sha(__file__),
                  preview_sha256=sha(out/"pole.png"), support_y=[Y0,Y1-1], inputs=info, rows=rows,
                  summary=summary, gpu_queries=0, appearance_pass=None,
                  definitions=dict(step_px="Tilt-corrected centre jump over 10 rows, 7-row medians",
                    kink_px="Departure from chord between centres 22 rows above and below",
                    gap_px="Longest consecutive run without bilateral shaft contrast",
                    width_step_px="Largest width difference across 10 rows, 7-row medians",
                    retention="Median (method - unedited ReCam) / (edited 35K - unedited 35K)",
                    retention_photo="Same as retention, relative to the same-raw actual camera instead of ReCam",
                    width_change="Absolute consecutive frame change in median shaft width",
                    reliable="At least 70 percent measured rows, not a visual verdict"))
    with (out/"assessment.json").open("x",encoding="utf8") as stream:
        json.dump(result,stream,sort_keys=True,separators=(",",":"),allow_nan=False)
    print("Assessment",sha(out/"assessment.json"), "preview", result["preview_sha256"])
    for k in data:
        print(k,summary[k],rows[4]["scores"][k])


def self_test():
    """Controlled discontinuities on the native output lattice."""
    y,x = np.indices((480,832))
    def synthetic(step=0, width=0, gap=0):
        centre = 155+(y>215)*step
        radius = 9+(y>314)*width/2
        image = np.full((480,832,3),[70,110,145],np.uint8)
        mask = (x>=centre-radius) & (x<centre+radius)
        mask[217:217+gap] = False
        image[mask] = [191,200,205]
        return morphology(tracks(image,155))
    require(synthetic()["step_px"] < .1 and 11 < synthetic(step=12)["step_px"] < 13 and
            7 < synthetic(width=8)["width_step_px"] < 9 and
            47 <= synthetic(gap=50)["gap_px"] <= 51 and
            not morphology(tracks(np.zeros((480,832,3),np.uint8),155))["reliable"],
            "Synthetic pole test failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--method",action="append",default=[])
    args = parser.parse_args()
    self_test()
    assess(args.out,args.method)
