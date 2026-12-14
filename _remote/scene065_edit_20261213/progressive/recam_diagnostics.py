"""Read-only CPU checks on completed progressive ReCam stages.

Use the ReCam Python (same Pillow and imageio-ffmpeg as the sampler).
  python -Bu recam_diagnostics.py smoke gpu_runs/creep05_full01
  python -Bu recam_diagnostics.py first gpu_runs/creep05_full01 --json first.json
  python -Bu recam_diagnostics.py finish gpu_runs/creep05_full01 --json final.json --sheet final.jpg

Only the optional new report files are written. The metrics compare matched
RGB grids, not independent ground truth. No controller action or quality gate.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

import recam_stage as st
from recam_stage import read, require, sha, sampler


def local(path, expected):
    path = Path(path)
    require(path == expected and path.resolve(strict=True) == expected, f"Unexpected path {path}")
    return path


def native_rows(root, case):
    """Validate the camera receipts and all captured input files, including baseline RGB."""
    for cam in st.schedule.CAM:
        folder = root / "native" / case / cam
        doc = read(folder / "complete.json")
        for row in doc["rows"]:
            entry = folder / f"raw{row['raw']:03d}"
            files = row["files"]
            require(read(entry/"receipt.json") == row
                    and set(files) == {"base.png", "native.png", "owner.png", "base_owner.png"}
                    and all(sha(local(entry/name, entry/name)) == h for name, h in files.items()),
                    f"Changed capture {entry}")
        if cam == "front":
            front = doc["rows"]
    return front


def checked_window(root, pin, mode, start, repeat, pairs):
    """Reuse the released receipt, preprocessing and FFmpeg validators on disk."""
    folder = st.work(root, pin["case"], start)
    out = st.location(folder, mode, repeat)
    proof, digest = st.receipt(root, pin, mode, start, repeat)
    pair_path = local(proof["pair_path"], folder/"inputs/pair.json")
    if start not in pairs:
        pair = read(pair_path)
        require(pair["frame_count"] == 121 and all(r["camera"] == "front" for r in pair["rows"]),
                "Invalid input frame list")
        for row in pair["rows"]:
            local(row["condition"]["path"], pair_path.parent/"frames"/(row["key"]+".png"))
        sampler.validate_files(pair_path, pair)
        pairs[start] = pair
    attempt = Path(proof["attempt"])
    local(attempt, out/"attempts"/attempt.name)
    require(read(attempt/"complete.json") == proof, "Attempt and published receipt disagree")
    for key, name in (("video", "result_10hz.mp4"), ("checkpoint", "checkpoint.json"),
                      ("encoded_latents", "encoded_latents.pt"), ("scores", "scores.json")):
        local(proof[key]["path"], attempt/name)
    for frame, row in zip(proof["frames"], pairs[start]["rows"]):
        local(frame["path"], attempt/"frames"/(row["key"]+".png"))
        require(frame["timestamp_s"] == row["timestamp_s"] and
                frame["rgb_sha256"] != row["condition"]["rgb_sha256"], "Copied or mistimed output")
    prior = st.location(folder, "smoke", repeat) if mode == "restore" else None
    require(proof["cold_restore_from"] == (str(prior) if prior else None), "Wrong replay origin")
    check = read(attempt/"checkpoint.json")
    require(check["identity"] == proof["identity"] and
            check["encoded_latents_sha256"] == proof["encoded_latents"]["sha256"]
            and sampler.verify(out) == proof, "Window failed independent validation")
    return proof, digest


def rgb(path):
    with Image.open(path) as image:
        require(image.mode == "RGB" and image.size == (832, 480), f"Unexpected canvas {path}")
        return np.asarray(image, dtype=np.int16)


def mae(a, b):
    return float(np.abs(a-b).mean())


def summary(values):
    return {name: round(float(x), 5) for name, x in zip(
        ("mean", "median", "p95", "max"),
        (np.mean(values), np.median(values), np.percentile(values, 95), np.max(values)))}


def join_check(root, case, formal, hashes):
    path = root/"outputs"/case/"front.json"
    joined = read(path)
    gate = sha(root/"gate.json")
    require(read(root/"recam_complete.json") == dict(verified=True, gate=gate, joined=sha(path),
            case=case, formal=hashes, formal_steps=100, front_frames=199, training_updates=0,
            offline_only=True, human_verdict=None), "Wrong formal release")
    frames = {i: formal[0][i] if i < 99 else formal[78][i-78] for i in range(199)}
    rows = [dict(raw=i, path=f["path"], sha256=f["sha256"]) for i, f in frames.items()]
    require(joined["rows"] == rows and joined["gate"] == gate and joined["first_of_second"] == 99
            and joined["checkpoint"] == st.MODEL and joined["case"] == case
            and joined["camera"] == "front" and joined["fps"] == 10, "Wrong raw ownership")
    overlap = [mae(rgb(formal[0][i]["path"]), rgb(formal[78][i-78]["path"])) for i in range(78, 121)]
    require(joined["overlap_mae"] == overlap, "Overlap disagrees with the release")
    seam = {}
    for i, field in enumerate(("before_mae", "cut_mae", "after_mae"), 98):
        value = mae(rgb(frames[i-1]["path"]), rgb(frames[i]["path"]))
        require(joined[field] == value, f"Wrong seam metric {field}")
        seam[field] = round(value, 5)
    for start in (0, 78):
        seq = formal[start]
        seam[f"within_{start}_98_to_99"] = round(mae(rgb(seq[98-start]["path"]),
                                                      rgb(seq[99-start]["path"])), 5)
    return frames, dict(first_of_second=99, transitions=seam, overlap=summary(overlap),
                        overlap_raw078_120=[round(x, 5) for x in overlap],
                        worst_overlap_raw=int(np.argmax(overlap))+78, joined_sha256=sha(path))


def edge(img):
    """Mean absolute horizontal and vertical RGB gradient, in gray levels."""
    return float((np.abs(np.diff(img, axis=0)).mean()+np.abs(np.diff(img, axis=1)).mean())/2)


def timing(current, previous):
    x, y = current
    a, b = previous
    # Subtract stimulus motion before taking absolute values. int16 spans [-510, 510].
    residual = np.abs((y-x)-(b-a))
    tiles = residual.reshape(15, 32, 26, 32, 3).mean(axis=(1, 3, 4))
    iy, ix = np.unravel_index(tiles.argmax(), tiles.shape)
    return dict(input_dt=mae(x, a), output_dt=mae(y, b), residual_dt=float(residual.mean()),
                tile_dt=float(tiles[iy, ix]), tile_xy=[int(ix)*32, int(iy)*32])


def controls(case):
    return next(raws for names, raws in st.schedule.GROUPS.values() if case in names)


def images(root, case, i, source, frame):
    folder = root/"native"/case/"front"/f"raw{i:03d}"
    with Image.open(folder/"base.png") as im:
        base = np.asarray(sampler.prep.processed(im), dtype=np.int16)
    return base, rgb(source["path"]), rgb(frame["path"])


def measure(root, case, native, inputs, frames, joined):
    """Compute statistics within one sampling budget. Never splice engineering outputs."""
    raw_ids = sorted(frames)
    require(raw_ids == list(range(raw_ids[0], raw_ids[-1]+1)), "Noncontiguous output")
    keys = set(controls(case)) | {raw_ids[0], raw_ids[-1]}
    keys |= {i+d for i in controls(case) for d in (-1, 1)}
    if joined:
        keys.update(range(98, 105))
    prev, rows = None, []
    for i in raw_ids:
        base, x, y = images(root, case, i, inputs[i], frames[i])
        edit = native[i]["edit"]
        move = edit["a9_delta"] if case.startswith("creep") else edit["ego_delta"]
        row = dict(raw=i, displacement_m=float(np.linalg.norm(move)), edit_mae=mae(base, x),
                   output_input_mae=mae(y, x))
        if prev is not None:
            row.update(timing((x, y), prev))
        if i in keys:
            row.update(input_edge=edge(x), output_edge=edge(y))
        rows.append({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
        prev = x, y
    metrics = ("edit_mae", "output_input_mae", "input_dt", "output_dt", "residual_dt", "tile_dt")
    stats = {k: summary([r[k] for r in rows if k in r]) for k in metrics}
    tops = {k: [r["raw"] for r in sorted(rows[1:], key=lambda r: -r[k])[:5]]
            for k in ("residual_dt", "tile_dt", "output_dt")}
    interesting = keys.union(*(set(v) for v in tops.values()))
    return dict(raw_range=[raw_ids[0], raw_ids[-1]], count=len(rows), stats=stats,
                inspect_raw_desc=tops, samples=[r for r in rows if r["raw"] in interesting])


def sheet(path, root, case, label, inputs, frames, stream, joined):
    candidates = list(controls(case)) + ([98, 99, 103] if joined else [])
    candidates += [v[0] for v in stream["inspect_raw_desc"].values()]
    selected = sorted(set(candidates) & set(frames))
    w, h = 312, 180
    canvas = Image.new("RGB", (w*3, 26+h*len(selected)), "#101820")
    draw = ImageDraw.Draw(canvas)
    for j, text in enumerate(("Original 35K", "Edited 35K input", "ReCam " + label)):
        draw.text((j*w+8, 6), text, fill="white")
    for row, i in enumerate(selected):
        y = 26+row*h
        for j, arr in enumerate(images(root, case, i, inputs[i], frames[i])):
            thumb = Image.fromarray(arr.astype("uint8")).resize((w, h), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (j*w, y))
        draw.rectangle((0, y, 65, y+20), fill="#101820")
        draw.text((5, y+3), f"raw{i:03d}", fill="white")
    with path.open("xb") as file:
        canvas.save(file, format="JPEG", quality=92, subsampling=0)
    return dict(path=str(path), sha256=sha(path), raw=selected, stream=label)


def audit(root, phase, sheet_path=None):
    require(__debug__ and phase in st.PHASES, "Use Python without -O and a completed stage")
    local(root, st.HERE/"gpu_runs"/root.name)
    st.configure()
    pin = st.binding(root)
    case = pin["case"]
    require(pin == read(root/"recam_binding.json"), "ReCam binding changed")
    ffmpeg = sampler.c.ffmpeg_binary()
    deps = pin["dependencies"]
    require(str(ffmpeg) == deps["ffmpeg"] and sha(ffmpeg) == deps["ffmpeg_sha256"],
            "Use the exact ReCam Python environment and FFmpeg binary")
    native = native_rows(root, case)
    # These validators only read prior evidence. No review, run, or execute calls.
    st.gate_check(root, pin, "first" if phase == "smoke" else "finish")
    gate = read(root/"gate.json")
    pairs, windows, streams = {}, [], {}
    first, other = st.order(case)
    jobs = [(mode, p["start"], p["repeat"], p[key]) for p in gate["pairs"]
            for mode, key in (("smoke", "original"), ("restore", "restore"))]
    jobs.append(("entry", other, 0, gate["other_window"]))
    if phase != "smoke":
        jobs.append(("formal", first, 0, read(root/"recam_first.json")["formal"]))
    if phase == "finish":
        require(read(root/"recam_review_finish.json") ==
                dict(previous=sha(root/"recam_first.json"), reviewed=True), "Missing finish binding")
        jobs.append(("formal", other, 0, read(root/"recam_complete.json")["formal"][str(other)]))
    formal, hashes, candidates = {}, {}, {}
    for mode, start, repeat, expected in jobs:
        proof, digest = checked_window(root, pin, mode, start, repeat, pairs)
        require(expected == digest, "Window differs from gate or release")
        frames, ident = proof["frames"], proof["identity"]
        windows.append(dict(mode=mode, start=start, repeat=repeat, steps=ident["steps"],
                            cuda_s=round(proof["real_cuda_sampling_seconds"], 4),
                            peak_reserved_bytes=proof["peak_reserved_bytes"], receipt_sha256=digest,
                            frames=str(Path(proof["attempt"])/"frames"/"raw{raw:03d}.png")))
        if mode == "formal":
            formal[start], hashes[str(start)] = frames, digest
        elif phase == "smoke" and mode in ("smoke", "entry"):
            # Cold restores must already have identical RGB hashes to their corresponding smoke.
            candidates[f"{mode}_{start}_{repeat}"] = {start+j: f for j, f in enumerate(frames)}
    inputs = {}
    for start in (0, 78):
        for row in pairs[start]["rows"]:
            i, condition = row["raw"], row["condition"]
            require(i not in inputs or inputs[i]["rgb_sha256"] == condition["rgb_sha256"],
                    "Different inputs across overlapping windows")
            inputs[i] = condition
    seam = None
    if phase == "finish":
        candidates["joined_50"], seam = join_check(root, case, formal, hashes)
    elif phase == "first":
        candidates["first_50"] = {first+j: f for j, f in enumerate(formal[first])}
    for label, frames in candidates.items():
        streams[label] = measure(root, case, native, inputs, frames, phase == "finish")
    doc = dict(case=case, phase=phase, root=str(root), camera="front", checkpoint=st.MODEL,
               gate_sha256=sha(root/"gate.json"), code_sha256=sha(__file__),
               verified_capture_triplets=199, verified_windows=windows, seam=seam, streams=streams,
               control_raw=list(controls(case)), human_verdict=None, checks="file_and_replay_integrity",
               baseline="native/{case}/front/raw{raw:03d}/base.png",
               input="recam/{case}/front/native/{start}/inputs/frames/raw{raw:03d}.png",
               units="8-bit RGB MAE. dt ends at raw. residual_dt = MAE of output-input residual "
                     "across adjacent frames. tile_dt is its largest 32x32 mean, tile_xy top left. "
                     "edge is mean absolute spatial gradient. No motion compensation or ground truth.")
    if sheet_path:
        label = next(iter(candidates))
        doc["sheet"] = sheet(sheet_path, root, case, label, inputs, candidates[label],
                             streams[label], phase == "finish")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=st.PHASES)
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    for path, suffixes in ((args.json, (".json",)), (args.sheet, (".jpg", ".jpeg"))):
        if path:
            require(path.suffix.lower() in suffixes and path.parent.is_dir() and not path.exists(),
                    f"Use a new report file in an existing directory: {path}")
    doc = audit(args.root.absolute(), args.phase, args.sheet)
    text = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if args.json:
        with args.json.open("x", encoding="utf8") as f:
            f.write(text+"\n")
        print(args.json, sha(args.json), len(doc["verified_windows"]), "windows verified")
    else:
        print(text)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.exit(main())
