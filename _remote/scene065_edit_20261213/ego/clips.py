"""Publish physical replay videos or independently decode a local selected-media copy.

Linux:   python -B clips.py build             # first group, plus second when ready
         python -B clips.py build --all       # require both groups
Windows: python -B clips.py check --media ... --manifest ... --report ... [--all]

Only the eight named MP4s and checks/video.json are publication outputs.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REMOTE_FFMPEG = Path("/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/env/lib/python3.10/"
                     "site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
CHECKPOINT = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
W, H, N, FPS = 480, 320, 199, 10
# The first group's creation order differs from its visual order.
GROUPS = dict(triplet=(["log", "slow4", "fast4"], ["slow4", "log", "fast4"]),
              counterfactual=(["replay_brake", "idm_base", "idm_brake"],
                              ["replay_brake", "idm_base", "idm_brake"]))
ENCODING = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv", "-c:v", "libx264", "-preset", "medium", "-crf", "14",
            "-threads", "2", "-g", "10", "-keyint_min", "10", "-sc_threshold", "0",
            "-bf", "0", "-movflags", "+faststart"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def store(path, value):
    data = (json.dumps(value, sort_keys=True, allow_nan=False, indent=1)+"\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".%d.part" % os.getpid())
    tmp.write_bytes(data)
    tmp.replace(path)


def ffmpeg_path(explicit=None):
    exe = explicit or (REMOTE_FFMPEG if REMOTE_FFMPEG.is_file() else shutil.which("ffmpeg"))
    require(exe, "Provide --ffmpeg or place FFmpeg on PATH")
    return str(Path(exe).resolve(strict=True))


def ffmpeg_version(exe):
    return subprocess.check_output([exe, "-version"], timeout=15).splitlines()[0].decode()


def targets(group):
    _, panels = GROUPS[group]
    return {**{p: [p] for p in panels}, group: panels}


def calibration(rows, source):
    metrics = np.array([[r["calibration"][k] for k in ("mae", "p999", "maximum")] for r in rows])
    require(np.isfinite(metrics).all() and (metrics >= 0.).all() and metrics[:, 0].max() < .12
            and metrics[:, 1].max() <= 6. and metrics[:, 2].max() <= 255., "Failed replay calibration")
    if source == "archived_gpu_vs_gold":
        require(not metrics.any(), "Mismatched archived GPU baseline")
    return dict(source=source, frames=len(rows), mean_mae=float(metrics[:, 0].mean()),
                max_mae=float(metrics[:, 0].max()), max_mae_raw=rows[int(metrics[:, 0].argmax())]["raw"],
                max_p999=float(metrics[:, 1].max()), maximum=int(metrics[:, 2].max()))


def cpu_probes(root, binding):
    """Separate CPU spot checks. A previous capture script may have generated these."""
    probes = []
    for marker in sorted((root / "probe").glob("*/complete.json")):
        obj = load(marker)
        if obj.get("probe") is not True or obj.get("checkpoint") != CHECKPOINT:
            continue
        pins, rows = obj["binding"], obj["rows"]
        if any(pins.get(k) != binding[k] for k in ("poses", "profiles", "causal")):
            continue
        raw = [r["raw"] for r in rows]
        require(len(raw) == len(set(raw)) and all(i in range(N) for i in raw) and
                all(r.get("calibration_source", "cpu_vs_gold") == "cpu_vs_gold" for r in rows),
                "Bad CPU probe calibration")
        probes.append(dict(source_sha256=pins["source"], receipt_sha256=file_sha(marker), raw=raw,
                           cases=pins["cases"], calibration=calibration(rows, "cpu_vs_gold")))
    return probes


def sequence(root, group):
    names, _ = GROUPS[group]
    folder = root / "sequence" / "_".join(names)
    receipt = folder / "complete.json"
    data = load(receipt)
    pins = dict(cases=names, source=file_sha(root / "cpu_replay.py"))
    # Speed ran before the archived lead-owner filename fix. Check its
    # exact code and keep that execution bound to the original receipt.
    if group == "triplet" and data["binding"]["source"] == "8049a7546b98ab370afd2bdf749e33c310708ccdcc0a580f0f39c773326ffaa0":
        prior = root / "cpu_replay_speed.py"
        require(file_sha(prior)==data["binding"]["source"],"Missing original speed worker")
        pins["source"]=file_sha(prior)
    branches = {}
    for name in ("poses", "profiles", "causal"):
        path = root / "checks" / (name+".json")
        info = load(path)
        pins[name] = file_sha(path)
        if name == "poses":
            require(info["verified"] and info["checkpoint"] == CHECKPOINT and info["exposures"] == 3*N,
                    "Unverified poses")
        else:
            require(info["checkpoint_sha256"] == CHECKPOINT, "Unexpected trajectory checkpoint")
            branches.update(info["branches"])
    require(data["probe"] is False and data["checkpoint"] == CHECKPOINT and
            data["binding"] == load(folder / "binding.json") == pins, "Replay is unbound or a probe")
    rows = data["rows"]
    require([r["raw"] for r in rows] == list(range(N)), "Incomplete or reordered replay")
    require(all(row["calibration_source"] == "archived_gpu_vs_gold" for row in rows),
            "Expected a separately calibrated archived GPU base")
    files = {name: [] for name in names}
    origins = {name: dict(cpu=0, archived_gpu=0, intervals=[]) for name in names}
    for i, row in enumerate(rows):
        require(set(row["outputs"]) == set(names), "Case roster changed")
        for name in names:
            plan = branches[name]["rows"][i]
            entry = row["outputs"][name]
            idle = not any(plan["ego_delta_map_m"] + plan["a9_delta_map_m"])
            require(plan["raw"] == i and entry["identical_control"] == idle and
                    0 <= entry["changed"] <= W*H and (not idle or entry["changed"] == 0),
                    f"Control disagreement {name} raw{i:03d}")
            origin = entry["source"]
            require(origin == ("archived_gpu" if idle or name == "replay_brake" else "cpu"),
                    f"Wrong source {name} raw{i:03d}")
            origins[name][origin] += 1
            spans = origins[name]["intervals"]
            if spans and spans[-1]["source"] == origin:
                spans[-1]["end_raw"] = i
            else:
                spans.append(dict(source=origin, start_raw=i, end_raw=i))
            png = root / "sequence" / name / f"raw{i:03d}.png"
            require(file_sha(png) == entry["sha256"], f"Source changed {png}")
            files[name].append((png, entry["sha256"]))
    return files, dict(binding=pins, complete_sha256=file_sha(receipt), sources=origins,
                       calibration=calibration(rows, "archived_gpu_vs_gold"))


def decode(exe, path, width, samples=None):
    """Check native YUV hashes and every container timestamp, then decode RGB."""
    base = [exe, "-v", "error", "-xerror", "-nostdin", "-threads", "2", "-i", str(path),
            "-map", "0:v:0", "-filter_threads", "1", "-fps_mode", "passthrough"]
    cmd = base + ["-enc_time_base", "1:1000000", "-pix_fmt", "yuv420p",
                  "-f", "framehash", "-hash", "sha256", "pipe:1"]
    lines = subprocess.check_output(cmd, text=True, timeout=240).splitlines()
    require(f"#dimensions 0: {width}x{H}" in lines and "#tb 0: 1/1000000" in lines,
            f"Wrong size or time base {path}")
    frames = [s.split(",") for s in lines if s and not s.startswith("#")]
    require(len(frames) == N, f"Expected {N} decoded frames in {path}")
    yuv = hashlib.sha256()
    dt = 1000000 // FPS
    for i, frame in enumerate(frames):
        require([int(s) for s in frame[:-1]] == [0, i*dt, i*dt, dt, width*H*3//2]
                and re.fullmatch("[0-9a-f]{64}", frame[-1].strip()), f"Invalid clock raw{i:03d}")
        yuv.update(bytes.fromhex(frame[-1]))
    rgb = hashlib.sha256()
    errors = []
    cmd = base + ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        with proc.stdout as pipe:
            for i in range(N):
                blob = pipe.read(width*H*3)
                require(len(blob) == width*H*3, f"Missing RGB raw{i:03d}")
                rgb.update(blob)
                if samples is not None:
                    img = np.frombuffer(blob, "u1").reshape(H, width, 3)
                    diff = abs(img[::4, ::4].astype("i2") - samples[i])
                    errors.append(diff.reshape(H//4, width//W, W//4, 3).mean(axis=(0, 2, 3)))
            require(not pipe.read(1), "Excess RGB data")
        require(proc.wait(timeout=90) == 0, "RGB decode failed")
    result = dict(decoded_yuv_sha256=yuv.hexdigest(), decoded_rgb_sha256=rgb.hexdigest())
    if errors:
        error = np.asarray(errors)
        require(error.max() < 8., f"Large sampled codec error in {path}")
        result.update(rgb_stride4_mae=float(error.mean()), max_frame_panel_mae=float(error.max()))
    return result


def encode(exe, media, case, panels, files):
    path = media / (case+".mp4")
    tmp = path.with_suffix(".%d.tmp.mp4" % os.getpid())
    width = len(panels)*W
    cmd = [exe, "-v", "error", "-xerror", "-nostdin", "-y", "-filter_threads", "1",
           "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{H}",
           "-framerate", str(FPS), "-i", "pipe:0", "-an", *ENCODING, str(tmp)]
    streams = [hashlib.sha256() for _ in panels]
    samples = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin as pipe:
            for i in range(N):
                canvas = np.empty((H, width, 3), np.uint8)
                for j, name in enumerate(panels):
                    src, expected = files[name][i]
                    data = src.read_bytes()
                    require(sha(data) == expected, f"Changed PNG {src}")
                    with Image.open(io.BytesIO(data)) as im:
                        require(im.mode == "RGB" and im.format == "PNG" and im.size == (W, H)
                                and getattr(im, "n_frames", 1) == 1, f"Unexpected source canvas {src}")
                        tile = np.asarray(im)
                        streams[j].update(tile.tobytes())
                        canvas[:, j*W:(j+1)*W] = tile
                samples.append(canvas[::4, ::4].copy())
                pipe.write(canvas.tobytes())
        require(proc.wait(timeout=240) == 0, "H.264 encoding failed")
    quality = decode(exe, tmp, width, samples)
    entry = dict(case=case, file=path.name, panels=panels, width=width, height=H, frames=N, fps=FPS,
                 bytes=tmp.stat().st_size, sha256=file_sha(tmp), input_rgb_sha256=[s.hexdigest() for s in streams],
                 **quality)
    tmp.replace(path)
    print(case, entry["bytes"], "bytes, sample MAE", round(entry["rgb_stride4_mae"], 3), flush=True)
    return entry


def verify_index(index, media, all_groups):
    require(index["verified"] is True and index["frames"] == N and index["fps"] == FPS and
            index["checkpoint"] == CHECKPOINT, "Unverified MP4 manifest")
    keys = set(index["groups"])
    require(keys == set(GROUPS) or (not all_groups and keys == {"triplet"}), "Incomplete clip groups")
    allowed = {case: p for key in keys for case, p in targets(key).items()}
    videos = {item["case"]: item for item in index["videos"]}
    require(len(videos) == len(index["videos"]) and videos.keys() == allowed.keys(), "Unexpected clip list")
    for case, panels in allowed.items():
        item = videos[case]
        require(item["file"] == case+".mp4" and item["panels"] == panels and item["width"] == W*len(panels)
                and item["height"] == H and item["frames"] == N and item["fps"] == FPS,
                f"Wrong video descriptor {case}")
        path = media / item["file"]
        require(path.stat().st_size == item["bytes"] > 0 and file_sha(path) == item["sha256"],
                f"Video file mismatch {case}")
        require(item["input_rgb_sha256"] == [videos[p]["input_rgb_sha256"][0] for p in panels],
                f"Panel order or source mismatch {case}")
    require(index["total_bytes"] == sum(v["bytes"] for v in videos.values()), "Different payload size")


def build(root, exe, all_groups=False):
    media = root / "media"
    media.mkdir(parents=True, exist_ok=True)
    manifest = root / "checks/video.json"
    old = load(manifest) if manifest.exists() else {}
    exporter = dict(source=file_sha(Path(__file__)), ffmpeg=ffmpeg_version(exe), settings=ENCODING)
    groups, videos = {}, []
    for group, (names, _) in GROUPS.items():
        if group != "triplet" and not (root / "sequence" / "_".join(names) / "complete.json").is_file():
            require(not all_groups and group not in old.get("groups", {}), "Counterfactual sequence missing")
            continue
        files, proof = sequence(root, group)
        groups[group] = proof
        cache = {}
        prior = old.get("exporter", {})
        # Only the owner *input lookup* changed since the first speed render.
        # Preserve which exporter actually encoded each cached file.
        compatible = (prior == exporter or
                      (group=="triplet" and prior.get("source")=="749719ab98adc278ef05079d62313a071e88bb9a9f032ff70cd873fe2b226cd5"
                       and prior.get("ffmpeg")==exporter["ffmpeg"] and prior.get("settings")==ENCODING))
        if compatible and old.get("groups", {}).get(group) == proof:
            cache = {item["case"]: item for item in old["videos"]}
        for case, panels in targets(group).items():
            item = cache.get(case)
            path = media / (case+".mp4")
            if not item or not path.is_file() or file_sha(path) != item["sha256"]:
                item = encode(exe, media, case, panels, files)
                item["encoded_by"] = exporter["source"]
            else:
                item.setdefault("encoded_by",prior["source"])
            videos.append(item)
    probes = cpu_probes(root, groups["triplet"]["binding"])
    index = dict(verified=True, fps=FPS, frames=N, checkpoint=CHECKPOINT, camera="front", cpu_probes=probes,
                 exporter=exporter, groups=groups, videos=videos, total_bytes=sum(v["bytes"] for v in videos))
    verify_index(index, media, all_groups)
    store(manifest, index)
    return index


def check_copy(manifest, media, exe, all_groups=False):
    index = load(manifest)
    verify_index(index, media, all_groups)
    checks = []
    for item in index["videos"]:
        result = decode(exe, media / item["file"], item["width"])
        require(result["decoded_yuv_sha256"] == item["decoded_yuv_sha256"], "Native decoded pixels differ")
        checks.append(dict(case=item["case"], file=item["file"], sha256=item["sha256"],
                           rgb_exact=result["decoded_rgb_sha256"] == item["decoded_rgb_sha256"], **result))
    return dict(verified=True, fps=FPS, frames=N, videos=checks, decoded_frames=N*len(checks),
                total_bytes=index["total_bytes"], rgb_exact=all(row["rgb_exact"] for row in checks),
                manifest_sha256=file_sha(manifest), ffmpeg=ffmpeg_version(exe))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "check"])
    p.add_argument("--all", action="store_true", help="Require both complete groups")
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--ffmpeg")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--media", type=Path)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    exe = ffmpeg_path(a.ffmpeg)
    if a.action == "build":
        require(not (a.manifest or a.media or a.report), "Use --root for publication")
        index = build(a.root, exe, a.all)
    else:
        manifest = a.manifest or a.root / "checks/video.json"
        index = check_copy(manifest, a.media or a.root / "media", exe, a.all)
        if a.report:
            require(a.report.resolve() != manifest.resolve(), "Use a separate local report")
            store(a.report, index)
    print(json.dumps(dict(verified=index["verified"], videos=len(index["videos"]),
                          decoded_frames=N*len(index["videos"]), total_bytes=index["total_bytes"],
                          rgb_exact=index.get("rgb_exact"))))


if __name__ == "__main__":
    main()
