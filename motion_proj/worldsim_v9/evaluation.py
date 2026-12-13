"""固定域评价；实拍 RGB 只在评价阶段读取。"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from .pipeline import rgb, read_json, write_json, digest
from .local_edit import sample, correspondence

VARIANTS = ["native", "baseline", "local8", "local16", "temporal", "guarded", "repair", "luma"]
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)

def summary(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return {"count": len(values), "mean": float(np.mean(values)), "median": float(np.median(values)),
            "p05": float(np.quantile(values, .05)), "p95": float(np.quantile(values, .95))} if values else {"count": 0}

def metric(a, b, mask):
    return float(np.abs(a.astype(np.float32) - b)[mask].mean()) if mask.any() else None

def gradients(image, reference, domain, marking=False):
    a, b = image @ LUMA, reference @ LUMA
    errors = []
    for axis in (0, 1):
        left = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        right = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        valid = domain[left] & domain[right]
        if marking:
            valid &= (np.abs(b[left] - b[right]) > 16) & (np.maximum(b[left], b[right]) > 120)
        error = np.abs((a[left] - a[right]) - (b[left] - b[right]))
        errors.append(error[valid])
    values = np.concatenate(errors)
    return float(values.mean()) if values.size else None, int(values.size)

def load_frames(manifest, root):
    OUT = Path(root)
    poses = dict(np.load(OUT / "inputs/poses.npz"))
    with np.load(OUT / "inputs/observation_masks.npz") as data:
        clear = np.unpackbits(data["clear_packed"], axis=2).astype(bool)
    frames = {}
    for raw in manifest["frame_ids"]:
        folder = OUT / f"inputs/frames/{raw:03d}"
        geometry = dict(np.load(folder / "geometry.npz"))
        images = {variant: {} for variant in VARIANTS}
        for field in ("static", "joint", "delete_a9"):
            images["native"][field] = rgb(folder / ("native_" + field + ".png")).astype(np.float32)
            images["baseline"][field] = rgb(folder / (field + ".png")).astype(np.float32)
            for variant in VARIANTS[2:]:
                images[variant][field] = rgb(OUT / f"variants/{variant}/{raw:03d}/{field}.png").astype(np.float32)
        core = rgb(OUT / f"variants/local8/{raw:03d}/core.png", "L") > 0
        mask = rgb(OUT / f"variants/local8/{raw:03d}/mask.png", "L") / 255
        wide = rgb(OUT / f"variants/local16/{raw:03d}/mask.png", "L") / 255
        frames[raw] = {"raw": raw, "native": images["native"]["static"], "geometry": geometry,
                       "images": images, "clear": clear[raw], "observation": rgb(folder / "observed.png").astype(np.float32),
                       "core": core, "ring": ((mask > 0) & (mask < 1)) | ((wide > 0) & (wide < 1)),
                       "keep": mask == 0}
    return frames, poses

def evaluate(root):
    OUT = Path(root)
    started = time.monotonic()
    manifest = read_json(OUT / "inputs/manifest.json")
    protocol = read_json(OUT / "protocol.json")
    frames, poses = load_frames(manifest, OUT)
    yy = np.indices((320, 480))[0]
    single, pairs = [], []
    previous = None
    for raw, frame in frames.items():
        geom = frame["geometry"]
        road = ((yy >= 176) & (geom["static_depth_m"] > .5) & (geom["static_depth_m"] < 100) & frame["clear"] &
                (geom["static_alpha"] > .8) & (geom["keep_static_weight"] > .8))
        row = {"raw": raw, "calibration": raw in protocol["calibration_frame_ids"],
               "contains_observed_rgb": manifest["frames"][str(raw)]["baseline_contains_observed_rgb"],
               "road_samples": int(road.sum()), "ring_samples": int((road & frame["ring"]).sum()), "metrics": {}}
        for variant in VARIANTS:
            image = frame["images"][variant]["joint"]
            error = ((image - frame["observation"]) / 255) ** 2
            marking, marking_count = gradients(image, frame["observation"], road, marking=True)
            seam, seam_count = gradients(image, frame["observation"], road & binary_dilation(frame["ring"], iterations=2))
            row["metrics"][variant] = {
                "road_mae_levels": metric(image, frame["observation"], road),
                "road_gradient_mae_levels": gradients(image, frame["observation"], road)[0],
                "marking_gradient_mae_levels": marking, "marking_edge_samples": marking_count,
                "ring_gradient_mae_levels": seam, "ring_edge_samples": seam_count,
                "psnr_db": float(-10 * np.log10(max(error.mean(), 1e-12))),
                "ring_road_mae_levels": metric(image, frame["observation"], road & frame["ring"]),
            }
        single.append(row)
        if previous is not None and raw == previous["raw"] + 1:
            xy, mask = correspondence(frame, previous, poses)
            z = geom["static_depth_m"]
            mask &= (yy >= 176) & (z > .5) & (z < 100) & (geom["static_alpha"] > .8)
            mask &= sample(previous["geometry"]["static_alpha"], xy) > .8
            mask &= frame["clear"] & (sample(previous["clear"].astype(np.float32), xy) > .999)
            # Same every-other-pixel sample grid as the existing public temporal report.
            mask &= (yy % 2 == 0) & (np.indices((320, 480))[1] % 2 == 0)
            pair = {"prev": previous["raw"], "raw": raw,
                    "calibration": row["calibration"] and previous["raw"] in protocol["calibration_frame_ids"],
                    "evaluation": raw in protocol["evaluation_frame_ids"] and previous["raw"] in protocol["evaluation_frame_ids"],
                    "contains_observed_rgb": row["contains_observed_rgb"] or manifest["frames"][str(previous["raw"])]["baseline_contains_observed_rgb"],
                    "metrics": {}, "samples": {}}
            for field, weight_key in (("static", "keep_static_weight"), ("joint", "keep_static_weight"), ("delete_a9", "remove_a9_static_weight")):
                valid = mask & (geom[weight_key] > .8) & (sample(previous["geometry"][weight_key], xy) > .8)
                domains = {"visible": valid,
                           "core": valid & frame["core"] & (sample(previous["core"].astype(np.float32), xy) > .999),
                           "ring": valid & (frame["ring"] | (sample(previous["ring"].astype(np.float32), xy) > .01)),
                           "keep": valid & frame["keep"] & (sample(previous["keep"].astype(np.float32), xy) > .999)}
                for region, domain in domains.items():
                    pair["samples"][field + "_" + region] = int(domain.sum())
                    for variant in VARIANTS:
                        difference = frame["images"][variant][field] - sample(previous["images"][variant][field], xy)
                        pair["metrics"][f"{variant}_{field}_{region}_mae_levels"] = float(np.abs(difference[domain]).mean()) if domain.sum() >= 16 else None
                if field == "joint":
                    difference = frame["observation"] - sample(previous["observation"], xy)
                    pair["observed_mae_levels"] = float(np.abs(difference[valid]).mean()) if valid.sum() >= 16 else None
            pairs.append(pair)
        previous = frame
        print("EVALUATED", raw, flush=True)
    write_json(OUT / "metrics/per_frame.json", single)
    write_json(OUT / "metrics/adjacent_pairs.json", pairs)
    result = {"frames": len(frames), "adjacent_pairs": len(pairs), "frame_ids": manifest["frame_ids"],
              "snapshot_sha256": manifest.get("snapshot_files_sha256"),
              "preexisting_observed_rgb_frames": [row["raw"] for row in single if row["contains_observed_rgb"]], "groups": {}}
    conditions = {
        "all": (lambda row: True, lambda row: True),
        "calibration": (lambda row: row["calibration"], lambda row: row["calibration"]),
        "evaluation": (lambda row: not row["calibration"], lambda row: row["evaluation"]),
        "without_observed_rgb": (lambda row: not row["contains_observed_rgb"], lambda row: not row["contains_observed_rgb"]),
        "opening": (lambda row: row["raw"] <= 24, lambda row: row["raw"] <= 24),
        "raw112_119": (lambda row: 112 <= row["raw"] <= 119, lambda row: 113 <= row["raw"] <= 119),
        "raw166_174": (lambda row: 166 <= row["raw"] <= 174, lambda row: 167 <= row["raw"] <= 174),
    }
    for name, (choose_frame, choose_pair) in conditions.items():
        selected_frames = [row for row in single if choose_frame(row)]
        selected_pairs = [row for row in pairs if choose_pair(row)]
        group = {"frames": len(selected_frames), "pairs": len(selected_pairs), "variants": {}, "temporal": {}}
        for variant in VARIANTS:
            group["variants"][variant] = {key: summary([row["metrics"][variant][key] for row in selected_frames])
                for key in ["road_mae_levels", "road_gradient_mae_levels", "marking_gradient_mae_levels", "ring_gradient_mae_levels", "ring_road_mae_levels", "psnr_db"]}
        for key in (pairs[0]["metrics"] if pairs else {}):
            group["temporal"][key] = summary([row["metrics"].get(key) for row in selected_pairs])
        group["observed_temporal"] = summary([row.get("observed_mae_levels") for row in selected_pairs])
        result["groups"][name] = group
    audits = read_json(OUT / "evidence/frame_audits.json")
    result["hard_checks"] = {key: max(audits[str(raw)][variant][key] for raw in frames for variant in VARIANTS[2:])
        for key in ["keep_max_error_levels", "core_max_error_levels", "vehicle_guard_max_error_levels"]}
    result["hard_checks"]["all_vehicle_png_sha_unchanged"] = all(
        audits[str(raw)][variant]["a20_rgba_sha256"] == digest(OUT / f"inputs/frames/{raw:03d}/a20.png") for raw in frames for variant in VARIANTS[2:])
    result["temporal_changed_pixels"] = sum(audits[str(raw)]["temporal"]["temporal"].get("changed_pixels", 0) for raw in frames)
    keep_fractions = [audits[str(raw)]["local8"]["keep_pixels"] / (480 * 320) for raw in frames if raw != 119]
    result["keep_fraction_excluding_anchor"] = float(np.mean(keep_fractions)) if keep_fractions else None
    # Selection uses only the registered calibration group; evaluation scores are not used.
    calibration = result["groups"]["calibration"]
    baseline = calibration["variants"]["baseline"]
    decisions = {}
    for variant in VARIANTS[2:]:
        scores = calibration["variants"][variant]
        required = ["road_mae_levels", "marking_gradient_mae_levels", "ring_gradient_mae_levels"]
        temporal_key = variant + "_joint_visible_mae_levels"
        base_key = "baseline_joint_visible_mae_levels"
        if (any("mean" not in scores[key] or "mean" not in baseline[key] for key in required) or
                "median" not in calibration["temporal"].get(temporal_key, {}) or
                "median" not in calibration["temporal"].get(base_key, {})):
            decisions[variant] = {"checks": {}, "passes": False, "temporal_median": None,
                                  "reason": "insufficient_calibration_samples"}
            continue
        guard = {key: scores[key]["mean"] <= baseline[key]["mean"] + .5 for key in
                 required}
        temporal = calibration["temporal"][variant + "_joint_visible_mae_levels"]["median"]
        base_temporal = calibration["temporal"]["baseline_joint_visible_mae_levels"]["median"]
        guard["temporal_improves"] = temporal < base_temporal
        decisions[variant] = {"checks": guard, "passes": all(guard.values()), "temporal_median": temporal,
                              "calibration_road_mae_change_levels": scores["road_mae_levels"]["mean"] - baseline["road_mae_levels"]["mean"]}
    # 早期数值最优候选回退了弱紫色残影；保留诊断分数，禁止重新自动晋升。
    release_candidates = ("repair", "luma")
    for variant, decision in decisions.items():
        decision["release_eligible"] = variant in release_candidates
    passing = [variant for variant in release_candidates if decisions[variant]["passes"]]
    result["decision"] = {"selected": min(passing, key=lambda name: decisions[name]["temporal_median"]) if passing else None,
                          "release_candidates": list(release_candidates),
                          "variants": decisions, "basis": "固定校准划分和≤0.5灰阶空间误差容差；仅含完整来源与弱色晕保护的repair/luma可晋升。repair核心RGB不变，luma另允许≤3灰阶等RGB亮度调整。子集选择不替代57帧结论。"}
    result["cpu_evaluation_wall_seconds"] = time.monotonic() - started
    write_json(OUT / "metrics/summary.json", result)
    print("RESULT", __import__("json").dumps({"decision": result["decision"], "all": result["groups"]["all"]["variants"],
          "temporal": {v: result["groups"]["all"]["temporal"].get(v + "_joint_visible_mae_levels", {"count": 0}) for v in VARIANTS}}, ensure_ascii=False), flush=True)
    return result
