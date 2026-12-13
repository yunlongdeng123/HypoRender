"""CPU audit of original-time traffic in the three single-variable 35K replays.

Run: python -Bu single/movement_audit.py single/r1
Checks the frame store against the original strip images and exposure table.
Reads no model tensors. No additional renders are issued.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from native import gpu


HERE = Path(__file__).resolve().parent
PHYSICS = gpu.S.parent / "hugsim_alignment_20261206/data"
CASES = ("a7_delete", "a9_speed", "ego_right_1")
METHODS = ("base",) + CASES
CAMS = ("front_left", "front", "front_right")
N = 199
TRACK_SHA = "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
# Distinct junction traversals. Keep a23 in mask accounting only: its box
# moves with a19, about a metre apart in XY but at a different height.
CANDIDATES = ("a10", "a1", "a11", "a12", "a19")
sha, read, check = gpu._sha, gpu._read, gpu._require


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def load_physics(path, plan):
    tracks = path / "physics/map_tracks.json.gz"
    catalog = read(HERE.parent / "candidates.json")
    aliases = read(HERE.parent / "registry.json")
    mapping = read(path / "actor_mapping.json")
    check(sha(tracks) == TRACK_SHA == plan["tracks_sha256"] and
          catalog["scene_key"] == "waymo-val-065" and catalog["sha256"] == aliases["catalog_sha"],
          "Unexpected physical source")
    data = json.loads(gzip.decompress(tracks.read_bytes()))
    frames = data["frames"]
    check([f["raw"] for f in frames] == list(range(N)), "Bad physical clock")
    tags, tracks_by_name = {}, {}
    for name, r in aliases["aliases"].items():
        if r["tag"] is None:
            continue
        tid, tag = catalog["aliases"][name], r["tag"]
        check(mapping["track_to_owner"][tid] == tag and mapping["owner_to_track"][str(tag)] == tid
              and data["track_indices"][tid] + 1 == r["object_id"], f"Wrong binding {name}")
        tags[name] = tag
        tracks_by_name[name] = tid
    check(len(set(tags.values())) == len(tags) and tags["a7"] == 8 and tags["a9"] == 10
          and all(aliases["aliases"][name]["renderable"] for name in CANDIDATES),
          "Unbound crossing candidate")
    positions = {name: [] for name in tags}
    for f, s in zip(frames, plan["rows"]):
        i = f["raw"]
        check(s["raw"] == i and f["timestamp_us"] == s["timestamp_us"], f"Different time base {i}")
        boxes = {b["track_id"]: b for b in f["boxes"]}
        for name, tid in tracks_by_name.items():
            box = boxes.get(tid)
            if box is not None:
                check(box["type"] == 1 and box["track_index"] == data["track_indices"][tid],
                      f"Bad track {name} {i}")
            positions[name].append(None if box is None else np.asarray(box["xyz"]) + f["map_offset"])
        yaw = boxes[tracks_by_name["a9"]]["yaw"]
        shift = np.asarray(s["a9_delta_map_m"])
        right = -np.asarray(f["ego"])[:3, 1]
        check(np.array_equal(positions["a9"][i], s["a9_position_map_m"])
              and np.array_equal(positions["a9"][i] + shift, s["a9_edited_position_map_m"])
              and np.allclose(shift, np.array([np.cos(yaw), np.sin(yaw), 0]) *
                              s["a9_longitudinal_delta_m"], atol=1e-10, rtol=0)
              and np.allclose(right, s["ego_right_map_m"], rtol=0, atol=1e-10)
              and abs(np.linalg.norm(right) - 1) < 1e-8, f"Wrong intervention {i}")
    return tags, positions


def source():
    _, cfg, _ = gpu.metadata()
    table = read(Path(cfg["front3_views"]))
    views = {(v["raw"], v["camera"]): v for v in table}
    check(len(table) == len(views) == 597, "Invalid physical view count")
    strips = (gpu.S / gpu.GOLD).parent
    manifest = read(strips / "manifest.json")
    items = {r["raw"]: r for r in manifest["frames"]}
    check(manifest["sha256"] == gpu.SHA and manifest["engineering"] is False
          and manifest["cameras"] == list(gpu.CAMS) and manifest["size"] == [1440, 320]
          and len(items) == len(manifest["frames"]) == N, "Wrong 35K strip set")
    return views, strips, items, cfg["front3_views_sha256"]


def png(path, expected, mode="RGB", width=480):
    data = path.read_bytes()
    check(digest(data) == expected, f"File changed {path}")
    with Image.open(io.BytesIO(data)) as im:
        check(im.format == "PNG" and im.mode == mode and im.size == (width, 320),
              f"Unexpected PNG {path}")
        return np.array(im)


def completions(run, plan_sha):
    docs, pins = {}, {}
    for case in CASES:
        pins[case] = {}
        for cam in CAMS:
            folder = run / "native" / case / cam
            marker = folder / "complete.json"
            doc = read(marker)
            binding = read(folder / "binding.json")
            check(all(doc[k] == val for k, val in binding.items())
                  and doc["case"] == case and doc["camera"] == cam and doc["checkpoint"] == gpu.SHA
                  and doc["probe"] is False and doc["training"] == 0
                  and [s["raw"] for s in doc["rows"]] == list(range(N)), f"Bad completion {marker}")
            for file in ("native.py", "capture_one.py", "../gpu_backend.py", "../registry.json",
                         "../candidates.json"):
                check(sha(HERE / file) == doc["pins"][file], f"Changed source {file}")
            if case != "a7_delete":
                check(doc["pins"]["speed.json"] == plan_sha, "Different intervention plan")
            pins[case][cam] = sha(marker)
            docs[case, cam] = doc["rows"]
    return docs, pins


def frame(folder, row, case, motion, gold, v):
    i = row["raw"]
    path = folder / f"raw{i:03d}"
    check(read(path / "receipt.json") == row and row["gold_error"] == 0, f"Wrong receipt {path}")
    edits = dict(a7_delete={"actor": "a7", "remove": True},
                 a9_speed={"actor": "a9", "move": motion["a9_delta_map_m"]},
                 ego_right_1={"shift": motion["ego_right_map_m"]})
    check(row["edit"] == edits[case], f"Additional or wrong control {path}")
    k, t = gpu.calibration(v)
    expect = t.copy()
    expect[:3, 3] += edits[case].get("shift", [0, 0, 0])
    actual = np.array(row["camera"])
    err = float(abs(actual[:3, 3] - expect[:3, 3]).max())
    terr = abs(v["model_timestamp"] - row["exposure"])
    check(np.array_equal(row["K"], k) and np.array_equal(actual[:, :3], t[:, :3])
          and np.array_equal(actual[3], t[3]) and err < 1.e-8 and terr < 1.e-7,
          f"Wrong camera or exposure {path}")
    def get(name, mode="RGB"):
        return png(path / name, row["files"][name], mode)
    base, edit = get("base.png"), get("native.png")
    check(np.array_equal(base, gold) and digest(base.tobytes()) == row["base"]
          and digest(edit.tobytes()) == row["rgb"]
          and int(np.any(base != edit, axis=-1).sum()) == row["changed"], f"RGB mismatch {path}")
    owner, ctrl = get("owner.png", "L"), get("base_owner.png", "L")
    if case == "a7_delete":
        check(not np.any(owner == 8) and row["target"]["8"]["n"] == 0, f"Residual a7 {path}")
    elif case == "a9_speed" and not np.any(motion["a9_delta_map_m"]):
        check(row["changed"] == 0 and np.array_equal(owner, ctrl), f"Identity changed {path}")
    return ctrl, owner, err, terr


def observations(owner, tags, pos, raw, stats):
    """Count dominant owners; no alpha threshold is recoverable from owner.png alone."""
    yy, xx = np.nonzero(owner)
    ids = owner[yy, xx]
    n = np.bincount(ids, minlength=256)
    sx = np.bincount(ids, weights=xx, minlength=256)
    sy = np.bincount(ids, weights=yy, minlength=256)
    values = {}
    for name, tag in tags.items():
        count = int(n[tag])
        if count:
            row = stats[name]
            row["mask_frames"] += 1
            if pos[name][raw] is None:
                row["mask_without_raw_box"].append(raw)
            else:
                row["with_raw_box"] += 1
        if name in CANDIDATES:
            values[name] = dict(n=count, cx=round(float(sx[tag])/count, 2) if count else None,
                                cy=round(float(sy[tag])/count, 2) if count else None)
    return values


def crossing(name, positions, sequence):
    rows = []
    for i, xyz in enumerate(positions):
        if xyz is not None:
            rows.append(dict(raw=i, xy_m=np.round(xyz[:2], 3).tolist(),
                             **{m: sequence[i][m][name] for m in METHODS}))
    common = [r for r in rows if min(r[m]["n"] for m in METHODS) >= 16]
    if len(common) < 12:
        return None
    # Same two raw instants for all four observations, chosen on base alone
    # within common visibility. This is an observed traverse, not total path length.
    start, stop = sorted([min(common, key=lambda r:r["base"]["cx"]),
                          max(common, key=lambda r:r["base"]["cx"])], key=lambda r:r["raw"])
    i, j = start["raw"], stop["raw"]
    span = [r for r in rows if i <= r["raw"] <= j]
    v = positions[j][:2] - positions[i][:2]
    length = float(np.linalg.norm(v))
    summary = {}
    for method in METHODS:
        usable = [r for r in span if r[method]["n"] >= 16]
        dx = stop[method]["cx"] - start[method]["cx"]
        summary[method] = dict(dx_px=round(dx, 2), visible_frames=len(usable),
                               zero_mask_frames=sum(r[method]["n"] == 0 for r in span),
                               small_mask_frames=sum(0 < r[method]["n"] < 16 for r in span),
                               mean_abs_dx_vs_base_px=round(float(np.mean([
                                   abs(r[method]["cx"] - r["base"]["cx"]) for r in span
                                   if min(r[method]["n"], r["base"]["n"]) >= 16])), 2))
    dx = summary["base"]["dx_px"]
    if j-i < 10 or length < 5 or min(np.sign(dx)*s["dx_px"] for s in summary.values()) < 50:
        return None
    return dict(actor=name, direction="right_to_left" if dx < 0 else "left_to_right",
                raw_start=i, raw_end=j, first=start, last=stop, common_frames=sum(
                    i <= r["raw"] <= j for r in common), map_displacement_m=round(length, 3),
                map_delta_xy_m=np.round(v, 3).tolist(), summary=summary, rows=rows)


def audit(run):
    plan_path = HERE / "speed.json"
    plan = read(plan_path)
    check(plan["checkpoint_sha256"] == gpu.SHA and len(plan["rows"]) == N, "Wrong plan")
    tags, positions = load_physics(PHYSICS, plan)
    views, strips, items, table_sha = source()
    docs, pins = completions(run, sha(plan_path))
    stats = {cam:{m:{name:dict(mask_frames=0, with_raw_box=0, mask_without_raw_box=[])
                     for name in tags} for m in METHODS} for cam in CAMS}
    sequence, clock = [], []
    pose_error = time_error = 0.
    changed = {case:{cam:0 for cam in CAMS} for case in CASES}
    for i, motion in enumerate(plan["rows"]):
        gold = png(strips / items[i]["file"], items[i]["sha256"], width=1440)
        tick = {}
        for c, cam in enumerate(CAMS):
            v = views[i, gpu.CAMS[c]]
            check(v["frame_timestamp_us"] == motion["timestamp_us"], f"Wrong frame time {i}")
            tick[cam] = dict(model_timestamp=v["model_timestamp"], timestamp_s=v["timestamp_s"])
            if i:
                check(all(tick[cam][k] > clock[-1][cam][k] for k in tick[cam]), f"Frozen clock {i}")
            masks, control = {}, None
            for case in CASES:
                r = docs[case, cam][i]
                ctrl, masks[case], e, t = frame(run / "native" / case / cam, r, case, motion,
                                               gold[:, 480*c:480*(c+1)], v)
                pose_error, time_error = max(pose_error, e), max(time_error, t)
                if control is None:
                    masks["base"] = ctrl
                    control = (r["base"], r["source"], r["exposure"], r["K"])
                else:
                    check(control == (r["base"], r["source"], r["exposure"], r["K"])
                          and np.array_equal(masks["base"], ctrl), f"Wrong base {i} {cam}")
                changed[case][cam] += int(r["changed"] > 0)
            sample = {m:observations(mask, tags, positions, i, stats[cam][m]) for m, mask in masks.items()}
            if cam == "front":
                sequence.append(sample)
        clock.append(dict(raw=i, timestamp_us=motion["timestamp_us"], **tick))
        if i % 25 == 0:
            print("movement receipts", i+1, "/", N, flush=True)
    found = [crossing(name, positions[name], sequence) for name in CANDIDATES]
    found = sorted([r for r in found if r], key=lambda r: -abs(r["summary"]["base"]["dx_px"]))
    chosen = []
    for d in ("right_to_left", "left_to_right"):
        chosen.extend([r for r in found if r["direction"] == d][:1])
    chosen.extend([r for r in found if r not in chosen][:3-len(chosen)])
    result = dict(
        schema="scene065.movement.v1", passed=len(chosen) >= 2, checkpoint=gpu.SHA,
        counts=dict(raw=N, cameras=3, cases=3, receipts=N*9, owner_png=N*18, rgb_png=N*18,
                    original_triplets=N, matched_base_views=N*3, crossing_tracks=len(chosen)),
        checks=dict(exact_edits=True, matched_original_rgb=True, matched_control_owner=True,
                    a7_removed=True, a9_only=True, ego_right_rigid=True,
                    max_camera_translation_error_m=pose_error, max_model_time_error=time_error,
                    changed_frames=changed),
        sources=dict(complete_sha256=pins, camera_table_sha256=table_sha,
                     strip_manifest_sha256=sha(strips / "manifest.json"), tracks_sha256=TRACK_SHA,
                     speed_sha256=sha(plan_path), candidates_sha256=sha(HERE.parent / "candidates.json"),
                     registry_sha256=sha(HERE.parent / "registry.json")),
        definitions=dict(
            crossing="front, 480x320, common endpoints >=16 dominant-owner pixels in every group",
            cx="mean pixel x, zero-based, right positive", cy="mean pixel y, down positive",
            n="dominant-owner pixels, no recovered alpha threshold, null centroid when absent",
            xy_m="physical raw box centre plus map offset, not an image-derived pose",
            mask_without_raw_box="mask present without matching raw annotation, excluded from crossing",
            zero_mask_frames="no dominant pixels; occlusion, low contribution or outside view unresolved",
            time="each physical camera at original exposure of the same raw, no retiming"),
        crossing=chosen, owner_visibility=stats, exposures=clock)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    run = p.parse_args().run.resolve(strict=True)
    result = audit(run)
    path = run / "movement_audit.json"
    data = (json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n").encode()
    check(len(data) < 1_000_000, "Review JSON exceeds transfer budget")
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_bytes(data)
    tmp.replace(path)
    print(json.dumps(dict(passed=result["passed"], counts=result["counts"], bytes=len(data),
                          sha256=sha(path), actors=[r["actor"] for r in result["crossing"]])))
    check(result["passed"], "Insufficient jointly visible crossing vehicles")


if __name__ == "__main__":
    main()
