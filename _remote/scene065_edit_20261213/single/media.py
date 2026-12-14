"""Export a resumable CPU review of verified single-variable scene-065 replays.

python -Bu single/media.py single/r1 single/r1/review
Only complete camera streams become visible. The manifest lists media, never raw inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from PIL import Image, __version__ as PIL_VERSION


HERE = Path(__file__).resolve().parent
KEEP = Path("/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211/recam/merged/keep")
SHA = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CASES = ("a7_delete", "a9_speed", "ego_right_1")
CAMS = ("front", "front_left", "front_right")
OUTPUTS = ("qwen", "candidate", "recam")
N, FPS, W, H = 199, 10, 832, 480
VIEW = dict(s1_native=[480, 320], bilinear_resize=[832, 555], crop_xywh=[0, 38, W, H],
            recam_native=[W, H], order=["front_left", "front", "front_right"])
ENCODING = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2",
            "-crf", "18", "-g", "10", "-keyint_min", "10", "-sc_threshold", "0", "-bf", "0",
            "-movflags", "+faststart"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(packed(obj)).hexdigest()


def store(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = packed(obj) + b"\n"
    if path.is_file() and path.read_bytes() == payload:
        return
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_bytes(payload)
    tmp.replace(path)


def ffmpeg_binary():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe = get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
    check(exe, "Install imageio_ffmpeg or provide FFmpeg on PATH")
    return Path(exe).resolve(strict=True)


def canvas(image):
    """Same PIL resize and integer top crop as gpu_eval/media_build.py."""
    return (image if image.size == (W, H) else
            image.resize((832, 555), Image.Resampling.BILINEAR).crop((0, 38, W, 518)))


def decode(ffmpeg, path, count):
    """Independent full decode with presentation clock and ordered RGB hashes."""
    cmd = [ffmpeg, "-v", "error", "-xerror", "-nostdin", "-threads", "2", "-i", path,
           "-map", "0:v:0", "-filter_threads", "1", "-fps_mode", "passthrough",
           "-pix_fmt", "rgb24", "-f", "framehash", "-hash", "sha256", "pipe:1"]
    lines = subprocess.check_output(cmd, text=True, timeout=240).splitlines()
    check(f"#dimensions 0: {W}x{H}" in lines and "#tb 0: 1/10" in lines, "Wrong display size or clock")
    frames = [line.split(",") for line in lines if line and not line.startswith("#")]
    check(len(frames) == count, "Truncated video")
    hashes = []
    for i, line in enumerate(frames):
        check([int(v) for v in line[:-1]] == [0, i, i, 1, W*H*3] and
              re.fullmatch("[0-9a-f]{64}", line[-1].strip()), "Invalid frame timestamp")
        hashes.append(line[-1].strip())
    return digest(hashes)


def encode(ffmpeg, tmp, frames):
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-y", "-filter_threads", "1",
           "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{W}x{H}",
           "-framerate", str(FPS), "-i", "pipe:0", "-an", *ENCODING, tmp]
    sizes, original, displayed = set(), [], []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin as pipe:
            for path, expected in frames:
                data = path.read_bytes()
                check(hashlib.sha256(data).hexdigest() == expected, f"Changed input {path}")
                with Image.open(io.BytesIO(data)) as image:
                    sizes.add(image.size)
                    check(image.format == "PNG" and image.mode == "RGB" and image.n_frames == 1
                          and image.size in ((480, 320), (W, H)) and len(sizes) == 1,
                          f"Unexpected source canvas {path}")
                    rgb = image.tobytes()
                    original.append(hashlib.sha256(rgb).hexdigest())
                    raw = rgb if image.size == (W, H) else canvas(image).tobytes()
                    displayed.append(hashlib.sha256(raw).hexdigest())
                    pipe.write(raw)
        check(proc.wait(timeout=240) == 0, "H.264 encoding failed")
    check(0 < tmp.stat().st_size <= 40_000_000, "MP4 exceeds selected-media receiver limit")
    return dict(input_size=list(sizes.pop()), input_rgb_sequence_sha256=digest(original),
                source_rgb_sequence_sha256=digest(displayed),
                decoded_rgb_sequence_sha256=decode(ffmpeg, tmp, len(frames)))


class Publisher:
    def __init__(self, run, dest, keep, speed):
        self.run = Path(run).resolve(strict=True)
        self.dest = Path(dest).resolve()
        self.keep = Path(keep)
        self.speed = Path(speed)
        self.ffmpeg = ffmpeg_binary()
        self.spec = dict(script=sha(Path(__file__)), ffmpeg=sha(self.ffmpeg), pillow=PIL_VERSION,
                         settings=ENCODING, geometry=VIEW, fps=FPS)
        self.files, self.origins, self.recam, self.baselines = {}, {}, {}, {}
        self.reused = self.encoded = 0
        self.data = dict(version=1, checkpoint=SHA, fps=FPS, frames=N, raw_start=0,
                         exporter=self.spec, cases={}, files=[])

    def evidence(self, path):
        data = path.read_bytes()
        self.origins[path] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    def asset(self, receipt, method, frames, rgb):
        # Recheck even cached input bytes. A new path can legitimately reference
        # the exact same PNGs, e.g. the unmodified camera in two edit cases.
        for path, expected in frames:
            check(path.is_absolute() and path.suffix.lower() == ".png" and sha(path) == expected,
                  f"Invalid frame evidence {path}")
        signature = digest([self.spec, [h for _, h in frames]])
        cache = self.dest / ".cache" / f"{signature}.json"
        item = None
        if cache.is_file():
            old = json.loads(cache.read_bytes())
            if old.get("signature") == signature and re.fullmatch(r"videos/[a-f0-9]{64}\.mp4", old["path"]):
                file = self.dest / old["path"]
                if (file.is_file() and file.stat().st_size == old["bytes"] <= 40_000_000
                        and old["frames"] == len(frames) and sha(file) == old["sha256"]):
                    item = old
                    self.reused += 1
        if item is None:
            tmp = self.dest / f".{os.getpid()}.part.mp4"
            try:
                proof = encode(self.ffmpeg, tmp, frames)
                # Compressed PNG metadata can differ even when the displayed RGB agrees.
                target = "videos/" + digest([self.spec, proof["source_rgb_sequence_sha256"]]) + ".mp4"
                path = self.dest / target
                path.parent.mkdir(exist_ok=True, parents=True)
                file_sha = sha(tmp)
                if path.is_file() and sha(path) == file_sha:
                    tmp.unlink()
                else:
                    check(target not in self.files, "Conflicting encodes for one RGB stream")
                    tmp.replace(path)
                item = dict(path=target, bytes=path.stat().st_size, sha256=file_sha, signature=signature,
                            frames=len(frames), fps=FPS, width=W, height=H, raw_start=0, **proof)
                store(cache, item)
                self.encoded += 1
            finally:
                tmp.unlink(missing_ok=True)
        if method in ("native", "base", "base_recam"):
            size = [W, H] if method == "base_recam" else [480, 320]
            check(item["input_size"] == size, f"Wrong image geometry {receipt}")
        if any(h is not None for h in rgb):
            check(all(rgb) and item["input_rgb_sequence_sha256"] == digest(rgb),
                  f"Source pixels disagree with receipt {receipt}")
        self.files[item["path"]] = {k: item[k] for k in (
            "path", "bytes", "sha256", "frames", "fps", "width", "height", "raw_start",
            "source_rgb_sequence_sha256", "decoded_rgb_sequence_sha256")}
        return dict(item, complete_sha256=self.origins[receipt])

    def generated(self, receipt, case, method, cam):
        if not receipt.is_file():
            return None
        doc = self.evidence(receipt)
        rows = doc["rows"]
        if method == "base_recam":
            name = "CAM_" + cam.upper()
            check(doc["status"] == "RECAM_199_COMPLETE" and doc["camera"] == name
                  and doc["route"] == "keep" and doc["checkpoint_sha256"] == SHA
                  and doc.get("physical_offset_m", 0) == 0 and len(rows) == N
                  and all(r.get("camera", name) == name and r.get("stage", "recam") == "recam"
                          and r.get("offset_m", 0) == 0 for r in rows), f"Bad keep stream {receipt}")
            path_key, sha_key, rgb_key = "frame_path", "frame_sha256", "frame_rgb_sha256"
        else:
            check(doc["case"] == case and doc["method"] == method and doc["camera"] == cam
                  and doc["checkpoint"] == SHA and len(rows) in (121, N), f"Bad stream {receipt}")
            path_key, sha_key, rgb_key = "path", "sha256", "rgb_sha256"
        check([r["raw"] for r in rows] == list(range(len(rows))), f"Wrong raw order {receipt}")
        return self.asset(receipt, method, [(Path(r[path_key]), r[sha_key]) for r in rows],
                          [r.get(rgb_key) for r in rows])

    def case(self, case):
        rows = [dict(raw=i, t=i / FPS) for i in range(N)]
        videos = {}
        speed = None
        for cam in CAMS:
            folder = self.run / "native" / case / cam
            marker = folder / "complete.json"
            if not marker.is_file():
                continue
            doc = self.evidence(marker)
            if doc.get("probe") is True:
                continue
            inputs = doc["rows"]
            check(doc["case"] == case and doc["camera"] == cam and doc["checkpoint"] == SHA
                  and doc["probe"] is False and doc["training"] == 0
                  and [r["raw"] for r in inputs] == list(range(N))
                  and all(r["gold_error"] == 0 for r in inputs), f"Bad native receipt {marker}")
            if case != "a7_delete":
                if speed is None:
                    source = self.evidence(self.speed)
                    speed = source["rows"]
                    check(source["checkpoint_sha256"] == SHA and [r["raw"] for r in speed] == list(range(N)),
                          "Wrong motion plan")
                check(doc["pins"]["speed.json"] == self.origins[self.speed], "Different motion plan")
            for i, r in enumerate(inputs):
                if case == "a7_delete":
                    expected = dict(actor="a7", remove=True)
                    check(r["target"]["8"]["n"] == 0, f"a7 visible after removal {cam} {i}")
                    if cam == "front":
                        rows[i].update(a7_pixels=r["source"]["8"]["n"], a7_after=r["target"]["8"]["n"])
                elif case == "a9_speed":
                    s = speed[i]
                    expected = dict(actor="a9", move=s["a9_delta_map_m"])
                    rows[i].update(v0_mps=s["a9_speed_mps"], v_mps=s["a9_edited_speed_mps"],
                                   delta_m=s["a9_longitudinal_delta_m"],
                                   rear_gap_m=s["ego_to_a9_edited_m"], front_gap_m=s["a9_to_a20_edited_m"])
                else:
                    expected = dict(shift=speed[i]["ego_right_map_m"])
                    rows[i].update(offset_right_m=1.)
                check(r["edit"] == expected, f"Edit mismatched {case} {cam} {i}")
            raw_digest = digest([r["base"] for r in inputs])
            check(self.baselines.setdefault(cam, raw_digest) == raw_digest, f"Changed base {cam}")
            for method, rgb_key in (("base", "base"), ("native", "rgb")):
                filename = method + ".png"
                frames = [(folder / f"raw{r['raw']:03d}" / filename, r["files"][filename]) for r in inputs]
                videos.setdefault(method, {})[cam] = self.asset(marker, method, frames,
                                                               [r[rgb_key] for r in inputs])
            if cam not in self.recam:
                keep = self.keep / ("CAM_" + cam.upper()) / "complete.json"
                self.recam[cam] = self.generated(keep, case, "base_recam", cam)
            if self.recam[cam]:
                videos.setdefault("base_recam", {})[cam] = self.recam[cam]
            for method in OUTPUTS:
                path = self.run / "outputs" / case / method / cam / "complete.json"
                entry = self.generated(path, case, method, cam)
                if entry:
                    videos.setdefault(method, {})[cam] = entry
        if videos:
            self.data["cases"][case] = dict(fps=FPS, frames=N, raw_start=0, rows=rows, videos=videos)

    def build(self):
        for case in CASES:
            self.case(case)
        for path, expected in self.origins.items():
            check(sha(path) == expected, f"Receipt changed during export {path}")
        self.data["files"] = [self.files[k] for k in sorted(self.files)]
        self.data["total_bytes"] = sum(item["bytes"] for item in self.files.values())
        check(len(packed(self.data)) + 1 <= 2_200_000, "Manifest exceeds receiver limit")
        path = self.dest / "manifest.json"
        store(path, self.data)
        return dict(manifest=str(path), sha256=sha(path), files=len(self.files), encoded=self.encoded,
                    reused=self.reused, bytes=self.data["total_bytes"], cases=list(self.data["cases"]))


def publish(run, dest, keep=KEEP, speed=HERE / "speed.json"):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".publish.lock").open("ab") as lease:
        if sys.platform == "linux":
            import fcntl
            fcntl.flock(lease, fcntl.LOCK_EX)
        return Publisher(run, dest, keep, speed).build()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--keep", type=Path, default=KEEP)
    p.add_argument("--speed", type=Path, default=HERE / "speed.json")
    a = p.parse_args()
    print(json.dumps(publish(a.run, a.dest, a.keep, a.speed)))


if __name__ == "__main__":
    main()
