"""Recompute the five shared physical views from a WorldSim workspace root."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import PIL
import skimage
from PIL import Image
from skimage.metrics import structural_similarity


RAWS = (4, 39, 119, 134, 194)
CAMS = {"left": "CAM_FRONT_LEFT", "front": "CAM_FRONT", "right": "CAM_FRONT_RIGHT"}
S1 = "S1_front3_vehicle_box_only_20261210/step_005000/trial"
OMNI = "OmniRe_scene065_gpu_20261208/results/5k"
WIDTH = 832
EDGE = round(WIDTH * .15)
ZONES = {"inner": (0, EDGE), "middle": (EDGE, WIDTH - EDGE), "outer": (WIDTH - EDGE, WIDTH)}


def read(path):
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        if rgb.size != (480, 320):
            raise ValueError(f"Unexpected dimensions at {path}: {rgb.size}")
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        canvas = rgb.resize((WIDTH, 555), Image.Resampling.BILINEAR).crop((0, 38, WIDTH, 518))
        return np.asarray(canvas, dtype=np.float64), digest


def score(gt, prediction):
    mse = ((gt - prediction) ** 2).mean(axis=2)
    psnr = 10 * math.log10(255**2 / mse.mean())
    ssim = structural_similarity(gt, prediction, data_range=255, channel_axis=-1,
                                 gaussian_weights=True, use_sample_covariance=False)
    return dict(psnr=psnr, ssim=ssim, mse=float(mse.mean())), mse


def finish(item):
    item["delta"] = {k: item["omni"][k] - v for k, v in item["s1"].items()}
    if "zones" in item:
        total = -item["delta"]["mse"]
        for z in item["zones"].values():
            z["excess"] = (z["s1_mse"] - z["omni_mse"]) * z["width"] / WIDTH
            z["share"] = z["excess"] / total if total else None
        error = abs(sum(z["excess"] for z in item["zones"].values()) - total)
        if error > 1e-8:
            raise ValueError(f"Non-additive MSE by region: {error}")
        item["closure_error"] = error
    return item


def compare(base, raw, view):
    cam = CAMS[view]
    paths = {"gt": base / S1 / f"{raw:03d}_{cam}_gt.png",
             "s1": base / S1 / f"{raw:03d}_{cam}.png",
             "omni": base / OMNI / str(raw) / "yaw+0" / cam / "rgb.png"}
    row = dict(raw=raw, view=view, sha256={})
    gt, row["sha256"]["gt"] = read(paths["gt"])
    for model in ("s1", "omni"):
        pred, row["sha256"][model] = read(paths[model])
        row[model], mse = score(gt, pred)
        if view == "front":
            continue
        if view == "left":
            mse = mse[:, ::-1]
        for name, (a, b) in ZONES.items():
            z = row.setdefault("zones", {}).setdefault(name, {"width": b - a})
            z[model + "_mse"] = float(mse[:, a:b].mean())
    return finish(row)


def aggregate(rows):
    result = dict(n=len(rows))
    for model in ("s1", "omni"):
        result[model] = {k: float(np.mean([r[model][k] for r in rows])) for k in rows[0][model]}
    if all("zones" in r for r in rows):
        result["zones"] = {}
        for name, (a, b) in ZONES.items():
            z = result["zones"][name] = {"width": b - a}
            for k in ("s1_mse", "omni_mse"):
                z[k] = float(np.mean([r["zones"][name][k] for r in rows]))
    return finish(result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace", type=Path)
    cli.add_argument("--out", type=Path, default=Path(__file__).parent / "records" / "five.json")
    args = cli.parse_args()
    base = args.workspace / "deliverables" / "research"
    rows = [compare(base, raw, view) for raw in RAWS for view in CAMS]
    summary = {"all": aggregate(rows)}
    summary.update({v: aggregate([r for r in rows if r["view"] == v]) for v in CAMS})
    per_time = {str(t): aggregate([r for r in rows if r["raw"] == t]) for t in RAWS}
    result = {
        "source": {"s1": S1, "omni": OMNI, "cameras": CAMS,
                   "gt": "S1 trial GT", "omni_query": "yaw+0, time_mode=native, camera_refinement=false",
                   "split": "S1 held out, OmniRe fit", "sha256": "480x320 decoded row-major RGB uint8"},
        "protocol": {"canvas": "PIL RGB bilinear 832x555, crop rows [38,518)",
                     "metrics": "per-image PSNR in dB, Gaussian SSIM sigma 1.5 population moments, RGB [0,255]",
                     "aggregation": "arithmetic image means", "delta": "OmniRe minus S1",
                     "zones": "inner = rightmost on left camera, leftmost on right camera, not a visibility mask",
                     "excess": "(S1 zone MSE minus OmniRe zone MSE) times zone width / 832",
                     "share": "zone excess / full-frame excess, signed fraction, ratio after aggregation"},
        "versions": {"pillow": PIL.__version__, "numpy": np.__version__, "skimage": skimage.__version__},
        "summary": summary, "by_raw": per_time, "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
