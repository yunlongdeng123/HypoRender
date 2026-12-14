"""事后纹理诊断：同一固定道路域的原始 RGB 与高频运动对齐差。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .local_edit import correspondence, sample
from .reference_evaluation import road_domain, rgb, stage_path
from .reference_probe import WINDOWS, _frame, read, write


def statistic(values, mean=False):
    values=[v for v in values if v is not None]
    return float(np.mean(values) if mean else np.median(values)) if values else None


def diagnose(run, exports, source_s1, output, groups=("A", "B", "C", "D")):
    run, exports, source_s1, output = (Path(p).resolve() for p in (run, exports, source_s1, output))
    if output.exists():
        raise ValueError(f"保留已有诊断：{output}")
    manifest=read(run/"manifest.json")
    windows=manifest.get("windows",WINDOWS)
    with np.load(run / "assets/poses.npz") as z:
        poses = {key: z[key] for key in z.files}
    with np.load(run / "assets/vehicle_regions.npz") as z:
        regions = np.unpackbits(z["regions_packed"], axis=-1)[..., :480].astype(bool)
    with np.load(run / "assets/observation_masks.npz") as z:
        clear = np.unpackbits(z["clear_packed"], axis=-1)[..., :480].astype(bool)
    plane = np.asarray(read(run / "assets/ground.json")["ground_proxy"]["plane_world"])
    ids = [raw for sequence in windows.values() for raw in sequence]
    frames = {raw: _frame(run, raw) for raw in ids}
    domains = {raw: road_domain(run, raw, frames[raw]["geometry"], poses, regions, plane) for raw in ids}
    observed = {}
    for raw in ids:
        with np.load(source_s1 / f"cache/camera_{raw:03d}.npz") as z:
            observed[raw] = z["gt"].transpose(1, 2, 0).astype("f4") * 255
    observed_high = {raw: array - gaussian_filter(array, sigma=(2, 2, 0)) for raw, array in observed.items()}
    pairs, singles, rows = [], [], []
    for group in groups:
        for stage in ("background_prediction", "joint"):
            arrays = {raw: rgb(stage_path(run, exports, group, stage, raw)) for raw in ids}
            high = {raw: array - gaussian_filter(array, sigma=(2, 2, 0)) for raw, array in arrays.items()}
            for window, sequence in windows.items():
                for previous, current in zip(sequence, sequence[1:]):
                    if current == 119 or current != previous+1:
                        continue
                    xy, valid = correspondence(frames[current], frames[previous], poses)
                    mask = valid & domains[current] & (sample(domains[previous].astype("f4"), xy) > .999)
                    pairs.append({"group": group, "stage": stage, "window": window, "previous": previous, "current": current,
                                  "pixels": int(mask.sum()),
                                  "raw_RGB_mae": float(np.abs(arrays[current] - sample(arrays[previous], xy))[mask].mean()) if mask.any() else None,
                                  "highpass_RGB_mae": float(np.abs(high[current] - sample(high[previous], xy))[mask].mean()) if mask.any() else None})
            for raw in ids:
                if raw == 119:
                    continue
                mask = domains[raw] & clear[raw]
                singles.append({"group": group, "stage": stage, "raw": raw, "pixels": int(mask.sum()),
                                "highpass_rms": float(np.sqrt(np.mean(high[raw][mask]**2))) if mask.any() else None,
                                "observed_highpass_rms": float(np.sqrt(np.mean(observed_high[raw][mask]**2))) if mask.any() else None})
    observed_pairs = []
    for window, sequence in windows.items():
        for previous, current in zip(sequence, sequence[1:]):
            if current == 119 or current != previous+1:
                continue
            xy, valid = correspondence(frames[current], frames[previous], poses)
            mask = valid & domains[current] & (sample(domains[previous].astype("f4"), xy) > .999)
            observed_pairs.append({"window": window, "previous": previous, "current": current,
                                   "raw_RGB_mae": float(np.abs(observed[current] - sample(observed[previous], xy))[mask].mean()) if mask.any() else None,
                                   "highpass_RGB_mae": float(np.abs(observed_high[current] - sample(observed_high[previous], xy))[mask].mean()) if mask.any() else None})
    for group in groups:
        for stage in ("background_prediction", "joint"):
            for window in ("all", *windows):
                ps = [x for x in pairs if x["group"] == group and x["stage"] == stage and (window == "all" or x["window"] == window)]
                ss = [x for x in singles if x["group"] == group and x["stage"] == stage and (window == "all" or x["raw"] in windows[window])]
                rows.append({"group": group, "stage": stage, "window": window, "pair_count": len(ps),
                             "raw_RGB_temporal_median": statistic([x["raw_RGB_mae"] for x in ps]),
                             "highpass_RGB_temporal_median": statistic([x["highpass_RGB_mae"] for x in ps]),
                             "highpass_RMS_frame_mean": statistic([x["highpass_rms"] for x in ss],True),
                             "observed_highpass_RMS_frame_mean": statistic([x["observed_highpass_rms"] for x in ss],True)})
    result = {"posthoc": not manifest.get("texture_diagnostic_preplanned",False), "groups": list(groups), "export_scope": str(exports), "new_model_calls": 0,
              "scope": "same primary road domain; raw RGB and sigma2 highpass; diagnostic, not a preregistered winner score",
              "observed_temporal_reference": {window: {key: statistic([x[key] for x in observed_pairs if window == "all" or x["window"] == window])
                  for key in ("raw_RGB_mae", "highpass_RGB_mae")} for window in ("all", *windows)},
              "observed_reference_scope": "QUERY only, through the same native depth reprojection; not an error-free warp oracle",
              "rows": rows, "human_verdict": None}
    write(output / "pairs.json", pairs)
    write(output / "single_frames.json", singles)
    write(output / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "exports", "source-s1", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    args = parser.parse_args(argv)
    result = diagnose(args.run, args.exports, args.source_s1, args.output, args.groups)
    print({"groups": result["groups"], "posthoc": True, "new_model_calls": 0})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
