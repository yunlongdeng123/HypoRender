"""Measure the two bright bands at raw090 in the delivered a3 right view.

Run without arguments to verify all three PNGs and write checks/line_audit.json.
--preview prints measurements from the early local preview and writes nothing.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from schedule import CHECKS, MODEL, require, sha

ROOT = CHECKS.parent / "gpu"
CAMERA, RAW = "front_right", 90
WEIGHTS = [0.2126, 0.7152, 0.0722]


def inputs(preview):
    media = ROOT/"media"
    files = {}

    def checked(path, expected=None):
        digest = sha(path)
        require(expected is None or digest == expected, "Changed image " + path.name)
        with Image.open(path) as im:
            require(im.format == "PNG" and im.mode == "RGB" and im.size == (480, 320), path.name)
            rgb = np.asarray(im)
        files[path.name] = digest
        return rgb

    def manifest(name):
        path = ROOT/"checks"/name
        doc = json.loads(path.read_bytes())
        require(doc["case"] == "delete_a3" and doc["checkpoint"] == MODEL
                and doc["verified"] and doc["probe"], "Unverified " + name)
        files[name] = sha(path)
        return doc

    probe = manifest("delete_a3_probe01.json")
    row, = (r for r in probe["rows"] if r["raw"] == RAW and r["camera"] == CAMERA)
    require(row["log_file"] == "log_front_right_090.png" and row["file"] == "delete_a3_front_right_090.png"
            and row["a3_pixels"] == 0, "Wrong deletion or camera")
    logged = checked(media/row["log_file"], row["log_sha256"])
    native = checked(media/row["file"], row["sha256"])
    require(int(np.any(native != logged, axis=2).sum()) == row["changed"], "Changed native pair")
    if preview:
        result = checked(media.resolve().parent/"inspect/q_right_preview.png")
    else:
        qwen = manifest("qwen_front_right.json")
        require(qwen["camera"] == CAMERA and qwen["num_inference_steps"] == 40
                and qwen["source_sha256"] == row["sha256"] and qwen["seed"] == 42
                and not qwen["recam"], "Wrong diffusion input or settings")
        frame, = (r for r in qwen["rows"] if r["raw"] == RAW)
        require(frame["file"] == "delete_a3_front_right_090_qwen.png" and frame["route"] == "static_c",
                "Expected an actual Qwen composite")
        result = checked(media/frame["file"], frame["sha256"])
        require(hashlib.sha256(result.tobytes()).hexdigest() == frame["rgb_sha256"], "Qwen RGB mismatch")
    return logged, native, result, files


def paired_runs(mask, gap=0, width=1):
    """Measure exactly two runs per scanline. Gaps never count as bright pixels."""
    tracks = [[], []]
    support = np.zeros((2,) + mask.shape, dtype=bool)
    for i, line in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.pad(line.astype(np.int8), 1))).reshape(-1, 2)
        spans = []
        for left, right in edges:
            if spans and left - spans[-1][1] <= gap:
                spans[-1][1] = right
            else:
                spans.append([left, right])
        spans = [(a, b) for a, b in spans if b - a >= width]
        if len(spans) == 2:
            for j, (a, b) in enumerate(spans):
                tracks[j].append((i, (a + b - 1)/2))
                support[j, i, a:b] = line[a:b]
    return tracks, support


def fit(points, mask, vertical_scan):
    # Shallow reference lines are sampled column-wise, added bands row-wise.
    require(len(points) >= 2, "Insufficient paired support")
    t, center = np.asarray(points).T
    slope, intercept = np.polyfit(t, center, 1)
    angle = np.rad2deg(np.arctan(slope) if vertical_scan else np.arctan2(1., slope))
    y, x = np.nonzero(mask.T if vertical_scan else mask)
    ends = [list(p if vertical_scan else reversed(p)) for p in (points[0], points[-1])]
    return dict(angle_deg=round(float((angle + 90) % 180 - 90), 3),
                center_rmse_px=round(float(np.sqrt(np.mean((center - t*slope - intercept)**2))), 3),
                observed_center_ends_xy=ends, support_pixels=int(mask.sum()),
                bbox_xyxy=[int(x.min()), int(y.min()), int(x.max()), int(y.max())])


def measure(logged, native, result, *, return_mask=False):
    y, x = np.indices(native.shape[:2])
    roi = (x >= 240) & (y >= 240)
    same = np.all(logged == native, axis=2)
    base, after = native @ WEIGHTS, result @ WEIGHTS
    gain = after - base

    def patch(a):
        return np.lib.stride_tricks.sliding_window_view(np.pad(a, 2, mode="edge"), (5, 5))

    stable = roi & patch(same).all(axis=(-2, -1))
    eligible = stable & (patch(base).max(axis=(-2, -1)) < 115)
    white = eligible & (after >= 125) & (np.ptp(result, axis=2) <= 45)
    old = roi & same & (base >= 135)
    old_tracks, old_mask = paired_runs(old.T)
    old_lines = [fit(pts, mask, True) for pts, mask in zip(old_tracks, old_mask)]

    def detect(threshold):
        candidates = white & (gain >= threshold)
        tracks, support = paired_runs(candidates, gap=2, width=5)
        both = support.any(axis=0)
        require(not np.any(both & (old | ~same)), "Overlap with old markings or native edit")
        if return_mask:
            return both
        bands = [fit(pts, mask, False) for pts, mask in zip(tracks, support)]
        return dict(min_gain=threshold, paired_scanlines=len(tracks[0]), candidate_pixels=int(candidates.sum()),
                    support_pixels=int(both.sum()), bands=bands,
                    native_luma_mean=round(float(base[both].mean()), 3),
                    qwen_luma_mean=round(float(after[both].mean()), 3),
                    mean_gain=round(float(gain[both].mean()), 3),
                    median_gain=round(float(np.median(gain[both])), 3),
                    other_eligible_mean_gain=round(float(gain[eligible & ~candidates].mean()), 3))

    primary = detect(30)
    if return_mask:
        return primary
    sweep = []
    for t in (25, 35, 40):
        alt = detect(t)
        sweep.append(dict(min_gain=t, support_pixels=alt["support_pixels"],
                          paired_scanlines=alt["paired_scanlines"], angles=[b["angle_deg"] for b in alt["bands"]]))
    return dict(roi_xyxy=[240, 240, 479, 319], roi_pixels=int(roi.sum()),
                same_rgb_pixels=int(same.sum()), roi_same_rgb_pixels=int((roi & same).sum()),
                roi_same_5x5_pixels=int(stable.sum()), eligible_pixels=int(eligible.sum()),
                old_line_columns=len(old_tracks[0]), old_lines=old_lines, added=primary, sensitivity=sweep)


def main(preview):
    logged, native, result, files = inputs(preview)
    data = dict(case="delete_a3", camera=CAMERA, raw=RAW, checkpoint=MODEL, preview=preview, sha256=files,
                pipeline="原位图与原生删车图 → 相同邻域 → 排除原有亮线 → 比较 Qwen 亮度 → 拟合两条亮带",
                coordinates="480×320，左上角原点，x 向右，y 向下，角度以 +x 为基准，边框含端点",
                method=dict(luma_rgb_weights=WEIGHTS, scale=255, patch=5, patch_native_luma_lt=115,
                            reference_luma_min=135, qwen_luma_min=125, qwen_rgb_range_max=45,
                            max_horizontal_gap=2, min_run_width=5, count_filled_gaps=False),
                **measure(logged, native, result))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    if not preview:
        (ROOT/"checks/line_audit.json").write_bytes(payload.encode("utf-8"))
    print(json.dumps(data["added"], allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Use the early preview without writing a report")
    main(parser.parse_args().preview)
