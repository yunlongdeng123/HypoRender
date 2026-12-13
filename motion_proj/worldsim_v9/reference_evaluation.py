"""固定原生几何域的分阶段色度与轮廓评价；实拍仅用于事后评分。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

from .local_edit import correspondence, sample
from .reference_probe import WINDOWS, _frame, prediction, read, write


def rgb(path, size=(480, 320)):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != size:
            image = image.resize(size, Image.Resampling.BOX)
        return np.asarray(image).astype("f4")


def rgba(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGBA")).copy()


def ycbcr(array):
    matrix = np.array([[.299, .587, .114], [-.168736, -.331264, .5], [.5, -.418688, -.081312]], dtype="f4")
    return array @ matrix.T


def _stats(values):
    values = np.asarray(values, dtype=float)
    return {"count": len(values), "mean": float(values.mean()) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "p90": float(np.percentile(values, 90)) if len(values) else None}


def road_domain(run, raw, geometry, poses, regions, plane):
    yy, xx = np.indices((320, 480))
    rays = np.stack((xx, yy, np.ones_like(xx)), -1) @ np.linalg.inv(poses["K_raster"][raw]).T
    camera = rays * geometry["static_depth_m"][..., None]
    inverse = np.linalg.inv(poses["T_camera_from_world"][raw])
    world = camera @ inverse[:3, :3].T + inverse[:3, 3]
    vehicle = regions[raw].copy()
    reference_actor = rgba(run / f"groups/A/04_composite/{raw:03d}/a20.png")[..., 3] > 0
    vehicle |= reference_actor
    eligible = ((np.abs(world @ plane[:3] + plane[3]) < .3) & (geometry["static_alpha"] > .8) &
                (geometry["keep_static_weight"] > .8) & (geometry["remove_a9_static_weight"] > .8) &
                (yy >= 176) & ~binary_dilation(vehicle, iterations=8))
    # 深度/平面掩码存在离散孔洞；不把它们当成真实的图像边界反复腐蚀。
    # 车辆已有 8px 保护；低通评价只额外排除实际图像和道路 ROI 的边缘。
    return eligible & (yy >= 181) & (yy < 315) & (xx >= 5) & (xx < 475)


def stage_path(run, exports, group, stage, raw):
    if stage == "background_prediction":
        return run / prediction(group, "static", raw)
    return exports / group / f"{raw:03d}/{stage}.png"


def canonical_actor(actor, native):
    ys, xs = np.where(native[..., 3] >= 128)
    if not len(xs):
        return None
    box = (max(0, int(xs.min())-4), max(0, int(ys.min())-4),
           min(480, int(xs.max())+5), min(320, int(ys.max())+5))
    # 同一对象的屏幕支撑归一化代理，不将它视为精确的三维部件对应。
    image = Image.fromarray(actor).crop(box).resize((128, 128), Image.Resampling.BILINEAR)
    result = np.asarray(image).astype("f4") / 255
    return result


def evaluate(run, exports, source_s1, output, groups=("A", "B", "C", "D"), frame_ids=None):
    run, exports, source_s1, output = (Path(path).resolve() for path in (run, exports, source_s1, output))
    windows = read(run / "manifest.json").get("windows", WINDOWS)
    all_ids = [raw for window in windows.values() for raw in window]
    ids = all_ids if frame_ids is None else list(frame_ids)
    if not ids or ids != sorted(set(ids)) or not set(ids).issubset(all_ids):
        raise ValueError("评价帧必须是登记窗口中升序、不重复的子集")
    sequences = {name: [raw for raw in sequence if raw in ids] for name, sequence in windows.items()}
    with np.load(run / "assets/poses.npz", allow_pickle=False) as z:
        poses = {key: z[key] for key in z.files}
    with np.load(run / "assets/vehicle_regions.npz", allow_pickle=False) as z:
        regions = np.unpackbits(z["regions_packed"], axis=-1)[..., :480].astype(bool)
    with np.load(run / "assets/observation_masks.npz", allow_pickle=False) as z:
        clear = np.unpackbits(z["clear_packed"], axis=-1)[..., :480].astype(bool)
    plane = np.asarray(read(run / "assets/ground.json")["ground_proxy"]["plane_world"])
    frames = {raw: _frame(run, raw) for raw in ids}
    domains = {raw: road_domain(run, raw, frames[raw]["geometry"], poses, regions, plane) for raw in ids}
    stages = ("background_prediction", "static", "joint", "delete_a9")
    arrays = {(group, stage, raw): rgb(stage_path(run, exports, group, stage, raw))
              for group in groups for stage in stages for raw in ids}
    lowpass = {key: gaussian_filter(ycbcr(array), sigma=(2, 2, 0)) for key, array in arrays.items()}
    pair_rows, single_rows, actor_rows = [], [], []
    for window, sequence in sequences.items():
        for previous, current in zip(sequence, sequence[1:]):
            if current != previous + 1:
                continue
            xy, valid = correspondence(frames[current], frames[previous], poses)
            mask = valid & domains[current] & (sample(domains[previous].astype("f4"), xy) > .999)
            count = int(mask.sum())
            for group in groups:
                for stage in stages:
                    old = sample(lowpass[group, stage, previous], xy)
                    delta = np.abs(lowpass[group, stage, current] - old)
                    row = {"group": group, "stage": stage, "window": window, "previous": previous, "current": current,
                           "anchor_boundary": current == 119, "pixels": count,
                           "luma_mae": float(delta[mask, 0].mean()) if count else None,
                           "chroma_mae": float(delta[mask, 1:].mean()) if count else None,
                           "chroma_p90": float(np.percentile(delta[mask, 1:].mean(-1), 90)) if count else None}
                    pair_rows.append(row)
            for group in groups:
                a = canonical_actor(rgba(exports / group / f"{previous:03d}/a20.png"), rgba(run / f"assets/{previous:03d}/native_a20_rgba.png"))
                b = canonical_actor(rgba(exports / group / f"{current:03d}/a20.png"), rgba(run / f"assets/{current:03d}/native_a20_rgba.png"))
                row = {"group": group, "window": window, "previous": previous, "current": current,
                       "anchor_boundary": current == 119, "metric_scope": "native-screen-support-normalized contour proxy"}
                if a is None or b is None:
                    row["status"] = "empty_native_actor"
                else:
                    alpha_a, alpha_b = a[..., 3] >= .5, b[..., 3] >= .5
                    union = alpha_a | alpha_b
                    lower_union = union[64:]
                    row.update(status="measured", alpha128_iou=float((alpha_a & alpha_b).sum()/union.sum()) if union.any() else None,
                               alpha_mae=float(np.abs(a[..., 3]-b[..., 3]).mean()),
                               lower_half_alpha128_iou=float((alpha_a & alpha_b)[64:].sum()/lower_union.sum()) if lower_union.any() else None,
                               lower_half_alpha_mae=float(np.abs(a[64:, :, 3]-b[64:, :, 3]).mean()),
                               premul_rgb_mae=float(np.abs(a[..., :3]*a[..., 3:]-b[..., :3]*b[..., 3:]).mean()*255))
                actor_rows.append(row)
    for raw in ids:
        # 实拍属于 QUERY 评分输入，不进入模型、参考选择或阈值拟合。
        with np.load(source_s1 / f"cache/camera_{raw:03d}.npz", allow_pickle=False) as z:
            observed = z["gt"].transpose(1, 2, 0).astype("f4") * 255
        mask = domains[raw] & clear[raw]
        count = int(mask.sum())
        upper = (np.arange(320)[:, None] < 160) & clear[raw] & ~binary_dilation(regions[raw], iterations=8)
        upper_count = int(upper.sum())
        observed_hf = observed-gaussian_filter(observed, sigma=(2, 2, 0))
        observed_hf_rms = float(np.sqrt(np.mean(observed_hf[upper]**2))) if upper_count else None
        for group in groups:
            for stage in stages:
                error = np.abs(arrays[group, stage, raw] - observed)
                array = arrays[group, stage, raw]
                hf = array-gaussian_filter(array, sigma=(2, 2, 0))
                single_rows.append({"group": group, "stage": stage, "raw": raw, "pixels": count,
                                    "anchor": raw == 119, "visible_road_gt_rgb_mae": float(error[mask].mean()) if count else None,
                                    "upper_background_pixels": upper_count,
                                    "upper_background_rgb_mae": float(error[upper].mean()) if upper_count else None,
                                    "upper_background_hf_rms": float(np.sqrt(np.mean(hf[upper]**2))) if upper_count else None,
                                    "observed_upper_hf_rms": observed_hf_rms})
    summary = {"groups": list(groups), "frame_ids": ids, "windows": sequences, "new_observed_rgb_used_in_generation": False,
               "road_domain": "fixed native road plane <=0.3m, alpha and both joint W >0.8; native/A support dilated8; image/ROI margin5",
               "lowpass_sigma_px": 2, "chroma": "BT.601 Cb/Cr in 8-bit levels; Y reported separately",
               "development_set": True, "human_verdict": None, "problem_solved": False,
               "post_smoke_diagnostic": "upper visible background RGB error and high-frequency RMS; added after pilot texture artifacts",
               "not_measured": {"tree_shadow_events": "requires fixed semantic annotations and review",
                                "lane_marking_events": "requires fixed semantic annotations and review",
                                "physical_ground_contact": "no reliable wheel-ground truth; do not infer from alpha alone"},
               "road_temporal": [], "actor_temporal": [], "visible_road_quality": []}
    for group in groups:
        for stage in stages:
            for window in ("all", *windows):
                rows = [row for row in pair_rows if row["group"] == group and row["stage"] == stage and
                        not row["anchor_boundary"] and (window == "all" or row["window"] == window)]
                summary["road_temporal"].append({"group": group, "stage": stage, "window": window,
                    "chroma_mae": _stats([row["chroma_mae"] for row in rows if row["chroma_mae"] is not None]),
                    "luma_mae": _stats([row["luma_mae"] for row in rows if row["luma_mae"] is not None]),
                    "minimum_pair_pixels": min((row["pixels"] for row in rows), default=0)})
            for window in ("all", *windows):
                rows = [row for row in single_rows if row["group"] == group and row["stage"] == stage and not row["anchor"] and
                        (window == "all" or row["raw"] in windows[window])]
                summary["visible_road_quality"].append({"group": group, "stage": stage, "window": window,
                    "rgb_mae": _stats([row["visible_road_gt_rgb_mae"] for row in rows if row["visible_road_gt_rgb_mae"] is not None]),
                    "upper_rgb_mae": _stats([row["upper_background_rgb_mae"] for row in rows if row["upper_background_rgb_mae"] is not None]),
                    "upper_hf_rms": _stats([row["upper_background_hf_rms"] for row in rows if row["upper_background_hf_rms"] is not None])})
        for window in ("all", *windows):
            rows = [row for row in actor_rows if row["group"] == group and row.get("status") == "measured" and
                    not row["anchor_boundary"] and (window == "all" or row["window"] == window)]
            summary["actor_temporal"].append({"group": group, "window": window,
                "contour_iou": _stats([row["alpha128_iou"] for row in rows if row["alpha128_iou"] is not None]),
                "lower_half_contour_iou": _stats([row["lower_half_alpha128_iou"] for row in rows if row["lower_half_alpha128_iou"] is not None]),
                "alpha_mae": _stats([row["alpha_mae"] for row in rows])})
    write(output / "road_pairs.json", pair_rows)
    write(output / "actor_pairs.json", actor_rows)
    write(output / "single_frames.json", single_rows)
    write(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--source-s1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=list("ABCDN"), default=list("ABCD"))
    parser.add_argument("--frames", nargs="+", type=int)
    args = parser.parse_args(argv)
    summary = evaluate(args.run, args.exports, args.source_s1, args.output, args.groups, args.frames)
    print({"groups": summary["groups"], "frames": len(summary["frame_ids"])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
