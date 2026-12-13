"""Publish only queue-accepted scene-065 imagery. Run with the ReCam interpreter.

    python -Bu gpu_eval/media_build.py gpu_runs/scene065_01 gpu_eval/results/scene065_01/media

Repeat during the queue. Each published path is relative to manifest.json.
Missing cameras remain absent. A triple is encoded only after all three cameras
complete. The local receiver needs only manifest.json and its files list.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from PIL import Image, __version__ as PIL_VERSION


HERE = Path(__file__).resolve().parent
SHA = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
ROUTE = "scene065_dynamic_35k"
CAMS = ("front_left", "front", "front_right")
CASES = ("E4", "E5")
METHODS = ("native", "candidate", "recam")
W, H, N, FPS = 832, 480, 121, 10
PICKS = (0, 42, 48, 80, 120)
VIEW = dict(s1_native=[480,320], bilinear_resize=[832,555], crop_xywh=[0,38,W,H],
            recam_native=[W,H], order=list(CAMS), anchor_raw=70, step_range=[0,N-1], fps=FPS)
ENCODING = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2",
            "-crf", "16", "-g", "10", "-keyint_min", "10", "-sc_threshold", "0", "-bf", "0",
            "-movflags", "+faststart"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def read(path, expected=None):
    data = path.read_bytes()
    check(expected is None or hashlib.sha256(data).hexdigest() == expected, "Changed receipt " + str(path))
    return json.loads(data)


def ffmpeg_binary():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return Path(get_ffmpeg_exe()).resolve(strict=True)
    except ImportError:
        exe = shutil.which("ffmpeg")
        check(exe, "Use a Python environment with imageio_ffmpeg or install FFmpeg")
        return Path(exe).resolve(strict=True)


def rgb_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def canvas(image):
    """Identical to the frozen public ReCam preprocessing of each 480x320 frame."""
    check(image.size == (480,320) and image.mode == "RGB", "Unexpected S1 canvas")
    return image.resize((832,555), Image.Resampling.BILINEAR).crop((0,38,832,518))


@dataclass(frozen=True)
class Shot:
    path: Path
    sha256: str
    stage: str
    raw_rgb: str | None = None

    def image(self):
        with Image.open(self.path) as image:
            recam = self.stage.startswith(("E4_", "E5_"))
            check(image.mode == "RGB" and image.format == "PNG"
                  and image.size == ((W,H) if recam else (480,320)), "Wrong image " + str(self.path))
            check(not self.raw_rgb or rgb_hash(image) == self.raw_rgb, "Pixel mismatch " + str(self.path))
            return image.copy() if recam else canvas(image)


class Source:
    def __init__(self, run):
        self.run = run.resolve(strict=True)
        binding = self.run / "binding.json"
        self.binding = sha(binding)
        self.header = read(binding, self.binding)
        check(self.header["checkpoint"] == SHA and self.header["route"] == ROUTE
              and Path(self.header["folder"]) == self.run, "Wrong queue or checkpoint")
        self.gate = None
        self.stages, self.stills, self.windows, self.rows = {}, {}, {}, {}
        self.s1("probe", "probe")
        self.s1("s1_formal", "formal")
        for case in CASES:
            for cam in CAMS:
                self.recam(case, cam)

    def stage(self, name, action):
        stage = self.run / "stages" / name
        accepted = stage / "accepted.json"
        if not accepted.is_file():
            return None
        marker_sha = sha(accepted)
        marker = read(accepted, marker_sha)
        ticket = read(stage / "active.json", marker["request_sha256"])
        spec = ticket["spec"]
        check(spec["binding_sha256"] == self.binding and spec["stage"]["name"] == name
              and spec["stage"]["action"] == action and ticket["attempt"].isdigit(),
              "Stage not bound to this run: " + name)
        if action != "probe":
            gate = self.run / "smoke_gate.json"
            gate_sha = sha(gate)
            tests = read(gate, gate_sha)
            check(spec["gate_sha256"] == gate_sha and tests["binding_sha256"] == self.binding
                  and tests["requirements"]["paired_cuda_seconds"] >= 600
                  and tests["requirements"]["s1_cold_replay"] is True, "Invalid formal gate")
            self.gate = gate_sha
        out = stage / ticket["attempt"] / "out"
        check(str(out) == marker["output"] and out.resolve(strict=True) == out, "Unexpected output path")
        receipt = out / ("pair.json" if action == "prepare" else "complete.json")
        proof = read(receipt, marker["receipt_sha256"])
        self.stages[name] = dict(accepted_sha256=marker_sha, receipt_sha256=marker["receipt_sha256"],
                                 request_sha256=marker["request_sha256"])
        return out, proof

    def s1(self, name, mode):
        stage = self.stage(name, "probe" if mode == "probe" else "formal_s1")
        if stage is None:
            return
        out, proof = stage
        probe = mode == "probe"
        keys = proof["keys"]
        check(proof["mode"] == mode and proof["checkpoint"] == SHA and proof["anchor_raw"] == 70
              and proof["plan_sha256"] == self.header["frozen"]["plan.json"]
              and set(proof["cameras"]) == set(CAMS) and len(keys) == len(set(keys)) == proof["states"]
              and "a9_5" not in keys and (probe or len(keys) == 256), "Unexpected S1 stage")
        methods = ("native", "candidate", "static") if probe else ("native", "candidate")
        for key in keys:
            check(re.fullmatch("[a-zA-Z0-9_]+", key), "Unsafe state name")
            row = read(out / key / "receipt.json", proof["receipts"][key])
            check(row["key"] == key and row["checkpoint"] == SHA and row["anchor_raw"] == 70
                  and row["plan_sha256"] == proof["plan_sha256"], "Wrong S1 state " + key)
            if key.startswith(("E4_", "E5_")):
                check(row["timestamp"] == int(key[3:])/FPS, "Simulation timestamp mismatch")
            if not probe:
                self.rows[key] = proof["receipts"][key]
            for cam in CAMS:
                for method in methods:
                    filename = cam + "_" + method + ".png"
                    expected = row["files"][filename]
                    path = out / key / filename
                    check(sha(path) == expected, "Changed S1 frame " + str(path))
                    raw = row["views"][cam]["hashes"].get(method)
                    self.stills[key,method,cam] = Shot(path, expected, name, raw)
        if not probe:
            for case in CASES:
                for method in methods:
                    for cam in CAMS:
                        self.windows[case,method,cam] = [
                            self.stills[f"{case}_{i:03d}",method,cam] for i in range(N)]

    def recam(self, case, cam):
        name = case + "_" + cam
        stage = self.stage(name, "formal")
        if stage is None:
            return
        out, proof = stage
        inputs = self.stage(name + "_pair", "prepare")
        check(inputs and (case,"candidate",cam) in self.windows, "Missing formal S1 inputs")
        pair_out, pair = inputs
        ident = proof["identity"]
        check(proof["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE" and proof["phase"] == "formal"
              and proof["hardware"] == self.header["hardware"] and proof["cold_restore_from"] is None
              and ident["case"] == case and ident["camera"] == cam and ident["route"] == ROUTE
              and ident["checkpoint_sha256"] == SHA and ident["steps"] == 50 and ident["seed"] == 0
              and ident["offset_m"] == 0 and ident["anchor_raw"] == 70
              and ident["pair_sha256"] == self.stages[name + "_pair"]["receipt_sha256"]
              and proof["pair_path"] == str(pair_out / "pair.json")
              and len(proof["frames"]) == len(pair["rows"]) == N
              and pair["case"] == case and pair["camera"] == cam and pair["fps"] == FPS
              and pair["route"] == ROUTE and pair["verified_native_preprocessing"] == N,
              "Wrong ReCam output " + name)
        frames = []
        for i, (row, src) in enumerate(zip(proof["frames"], pair["rows"])):
            key = f"{case}_{i:03d}"
            candidate = self.stills[key,"candidate",cam]
            check(row["step"] == row["index"] == src["step"] == i
                  and row["key"] == src["key"] == key and row["timestamp_s"] == src["timestamp_s"] == i/FPS
                  and candidate.sha256 == src["input_sha256"] and str(candidate.path) == src["input_path"]
                  and src["receipt_sha256"] == self.rows[key] and src["source"] == src["condition"]
                  and row["rgb_sha256"] != src["source"]["rgb_sha256"], "Wrong ReCam source " + key)
            path = Path(row["path"]).resolve(strict=True)
            check(out in path.parents and path.name == key + ".png" and sha(path) == row["sha256"],
                  "ReCam frame changed " + key)
            frames.append(Shot(path, row["sha256"], name, row["rgb_sha256"]))
            self.stills[key,"recam",cam] = frames[-1]
        self.windows[case,"recam",cam] = frames


def decode(ffmpeg, path, width):
    """Hash the actual H.264 decode, including timestamps. Stationary steps may repeat."""
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-threads", "2", "-i", path,
           "-map", "0:v:0", "-filter_threads", "1", "-fps_mode", "passthrough",
           "-pix_fmt", "rgb24", "-f", "framehash", "-hash", "sha256", "pipe:1"]
    lines = subprocess.check_output(cmd, text=True, timeout=180).splitlines()
    check(f"#dimensions 0: {width}x{H}" in lines and "#tb 0: 1/10" in lines, "Decoded canvas/fps")
    data = [line.split(",") for line in lines if line and not line.startswith("#")]
    check(len(data) == N, "Video truncated")
    hashes = []
    for i, fields in enumerate(data):
        check([int(s) for s in fields[:-1]] == [0, i, i, 1, width*H*3]
              and re.fullmatch("[0-9a-f]{64}", fields[-1].strip()), "Bad display time")
        hashes.append(fields[-1].strip())
    return digest(hashes)


def encode(ffmpeg, path, streams):
    width = W * len(streams)
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-y", "-filter_threads", "1",
           "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{H}",
           "-framerate", str(FPS), "-i", "pipe:0", "-an", *ENCODING, path]
    pixels = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        with process.stdin as writer:
            for i in range(N):
                image = Image.new("RGB", (width,H))
                for j, frames in enumerate(streams):
                    image.paste(frames[i].image(), (W*j,0))
                raw = image.tobytes()
                pixels.append(hashlib.sha256(raw).hexdigest())
                writer.write(raw)
        check(process.wait(timeout=180) == 0, "H.264 encoding failed")
    return dict(frames=N, fps=FPS, source_rgb_sequence_sha256=digest(pixels),
                decoded_rgb_sequence_sha256=decode(ffmpeg, path, width))


class Publisher:
    def __init__(self, src, output):
        self.src = src
        self.dest = output.resolve()
        self.dest.mkdir(parents=True, exist_ok=True)
        self.manifest = self.dest / "manifest.json"
        self.ffmpeg = ffmpeg_binary()
        self.spec = dict(script=sha(Path(__file__)), ffmpeg=sha(self.ffmpeg), pillow=PIL_VERSION,
                         encoding=ENCODING, geometry=VIEW)
        self.previous = {}
        if self.manifest.exists():
            old = read(self.manifest)
            check(old["binding_sha256"] == src.binding, "Use a new publication folder for a new run")
            check(set(old["stages"]) <= set(src.stages), "Previously accepted stages disappeared")
            for name, proof in old["stages"].items():
                check(proof == src.stages[name], "Source stage changed " + name)
            self.previous = {f["path"]: f for f in old["files"]}
        self.data = dict(version=1, run=src.run.name, binding_sha256=src.binding,
                         smoke_gate_sha256=src.gate, checkpoint=SHA, stages=src.stages,
                         geometry=VIEW, exporter=self.spec, stills={}, videos={}, files=[])
        self.reused = 0

    def asset(self, key, method, cam, streams, video):
        sources = [[s.sha256 for s in frames] for frames in streams]
        signature = digest([self.spec, key, method, cam, sources])
        group, ext = ("videos", "mp4") if video else ("stills", "png")
        relative = f"{group}/{key}/{method}_{cam}_{signature[:12]}.{ext}"
        path = self.dest / relative
        width = W*len(streams)
        item = self.previous.get(relative)
        if item and item["signature"] == signature and path.is_file() and item["sha256"] == sha(path):
            self.reused += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.part." + ext)
            if video:
                extra = encode(self.ffmpeg, tmp, streams)
            else:
                source = streams[0][0]
                image = source.image()
                image.save(tmp, compress_level=4)
                with Image.open(tmp) as check_image:
                    check(rgb_hash(image) == rgb_hash(check_image), "PNG replay failed")
                extra = dict(source_sha256=source.sha256, rgb_sha256=rgb_hash(image))
            tmp.replace(path)
            item = dict(path=relative, sha256=sha(path), bytes=path.stat().st_size, width=width,
                        height=H, signature=signature, **extra)
        # The same pixels can graduate from probe to formal. Attribute them to
        # the accepted source in this snapshot even if the media bytes match.
        item = dict(item, stages=[frames[0].stage for frames in streams])
        self.data["files"].append(item)
        self.data[group].setdefault(key, {}).setdefault(method, {})[cam] = item

    def build(self, picked):
        for (key, method, cam), shot in sorted(self.src.stills.items()):
            if (not key.startswith(("E4_", "E5_")) or int(key[3:]) in PICKS
                    or key in picked or shot.stage == "probe"):
                self.asset(key, method, cam, [[shot]], False)
        for case in CASES:
            for method in METHODS:
                streams = []
                for cam in CAMS:
                    row = self.src.windows.get((case, method, cam))
                    if row:
                        self.asset(case, method, cam, [row], True)
                        streams.append(row)
                if len(streams) == 3:
                    self.asset(case, method, "triple", streams, True)
        files = self.data["files"]
        self.data["total_bytes"] = sum(f["bytes"] for f in files)
        self.data["recam_windows"] = sum(method == "recam" for _,method,_ in self.src.windows)
        self.data["extra_keys"] = sorted(picked)
        tmp = self.manifest.with_suffix(f".{os.getpid()}.part")
        tmp.write_text(json.dumps(self.data, sort_keys=True, separators=(",", ":"))+"\n", encoding="utf8")
        tmp.replace(self.manifest)
        return dict(manifest=str(self.manifest), sha256=sha(self.manifest), files=len(files),
                    reused=self.reused, bytes=self.data["total_bytes"], recam_windows=self.data["recam_windows"])


def publish(run, dest, picks=None):
    src = Source(run)
    if picks is None:
        default = HERE / "results" / run.name / "picks.json"
        picks = default if default.is_file() else None
    selected = read(picks) if picks else []
    check(isinstance(selected, list) and all(isinstance(k, str) and re.fullmatch("E[45]_[0-9]{3}", k)
          and int(k[3:]) < N for k in selected), "Expected a JSON array of simulation keys")
    return Publisher(src, dest).build(set(selected))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--picks", type=Path)
    a = p.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    with (a.dest / ".publish.lock").open("ab") as lease:
        if sys.platform == "linux":
            import fcntl
            fcntl.flock(lease, fcntl.LOCK_EX)
        print(json.dumps(publish(a.run, a.dest, a.picks)))


if __name__ == "__main__":
    main()
