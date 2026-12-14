"""Offline ReCam for raw070-anchored physical simulation, one camera per invocation.

Use the NovelView_video_priors_20261209/env/bin/python interpreter.
The external experiment controller owns the GPU lease and formal smoke gate.
This adapter never registers an upstream job or rewrites a released route.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image


sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
JOBS = Path("/root/autodl-tmp/_wsjob")
OLD = JOBS / "S1_front3_recam199_20261211" / "recam"
if not OLD.is_dir():
    OLD = HERE.parent / "S1_front3_recam199_20261211/stage/recam"
PINS = {
    "common.py": "321c165a9956caf257a714fd565c6529e251358f3cd5429b748d57a003386662",
    "run_window.py": "7981e3ecddb34fdb622a1e05025b0bcb9ab92b440965a09f62f7ae62f208b027",
    "prepare_inputs.py": "9b688d37350e4cdb634e029f09a49010ecf4055ca3740d45f7239bd01ce74f65",
}
for filename, digest in PINS.items():
    if hashlib.sha256((OLD / filename).read_bytes()).hexdigest() != digest:
        raise ValueError("Frozen ReCam helper changed: " + filename)
sys.path.insert(0, str(OLD))
import common as c
import prepare_inputs as prep
import run_window as window


ROUTE = "scene065_dynamic_35k"
CAMERAS = ("front_left", "front", "front_right")
CASES = ("E4", "E5")
VAE_SHA = "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"
VENDOR_SHA = "f4ef01edd1acef7437809c1dd975bb882976017b"
VENDOR_PINS = {
    "video.py": "1dc7f317918f47fc880909c770333a839f6954ddc79772991f260bf3fbafd64a",
    "camera.py": "de43e4562230a19fee869698788964ffa338f2aa5c6132932344ec34b2a6d526",
    "pipeline.py": "a567933f05326127ea180ec01c43111e967b0abbe135979f9177e0f5a6e45d9f",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


for module in (c, prep, window):
    require(Path(module.__file__).resolve().parent == OLD, "Unexpected helper import")


def vendor_check():
    for name, digest in VENDOR_PINS.items():
        require(c.sha(c.VENDOR / "src/recamdriving" / name) == digest, "Vendor mismatch: " + name)


def code():
    return dict(helpers=PINS, vendor=VENDOR_PINS, bridge=c.sha(__file__))


def destination(folder):
    path = folder.resolve()
    for frozen in (OLD.parent, c.BASE, c.UPSTREAM):
        require(path != frozen and frozen not in path.parents, "Frozen source cannot be an output")
    return path


def key(case, i):
    return f"{case}_{i:03d}"


def receipt_check(receipt, case, camera, i, digest):
    require(receipt["key"] == key(case, i) and receipt["checkpoint"] == c.CHECKPOINT_SHA,
            "Wrong simulation state or 35K checkpoint")
    require(abs(receipt["timestamp"] - i/10) < 1e-8, "Simulation clock mismatch")
    require(receipt["files"][camera + "_candidate.png"] == digest, "Candidate image mismatch")


def provenance(folder, case, camera, i):
    state = folder / key(case, i)
    info = state / "receipt.json"
    image = state / (camera + "_candidate.png")
    digest = c.sha(image)
    receipt_check(c.read(info), case, camera, i, digest)
    return dict(key=state.name, step=i, timestamp_s=i / 10, camera=camera,
                receipt_sha256=c.sha(info), input_path=str(image), input_sha256=digest)


def validate_protocol(pair):
    case, cam = pair["case"], pair["camera"]
    require(pair["route"] == ROUTE and case in CASES and cam in CAMERAS, "Unexpected route")
    require(pair["checkpoint_sha256"] == c.CHECKPOINT_SHA and pair["anchor_raw"] == 70,
            "Unexpected scene source")
    require(pair["lateral_offset_m"] == 0 and pair["frame_count"] == len(pair["rows"]) == 121
            and pair["fps"] == 10 and pair["source_condition_pose_equal"] is True,
            "Wrong ReCam input protocol")
    for i, row in enumerate(pair["rows"]):
        require(row["key"] == key(case, i) and row["step"] == i and row["camera"] == cam
                and row["timestamp_s"] == i/10 and row["source"] == row["condition"],
                "Input pair is inconsistent at simulation step " + str(i))


def validate_files(pair_path, pair):
    validate_protocol(pair)
    require(pair["code"] == code(), "Re-prepare in a fresh folder after a code change")
    folder = Path(pair["input_folder"])
    for i, row in enumerate(pair["rows"]):
        expected = provenance(folder, pair["case"], pair["camera"], i)
        require(all(row[n] == v for n, v in expected.items()), "Source receipt changed")
        image = pair_path.parent / "frames" / (row["key"] + ".png")
        source = row["source"]
        require(str(image) == source["path"] and c.sha(image) == source["sha256"],
                "Prepared image changed")
        with Image.open(image) as prepared, Image.open(row["input_path"]) as original:
            require(original.size == (480, 320) and original.mode == "RGB"
                    and prepared.size == (832, 480) and prepared.mode == "RGB"
                    and window.rgb_sha(prepared) == source["rgb_sha256"] == window.rgb_sha(prep.processed(original)),
                    "RGB preparation mismatch")


def prepare(folder, out, case, camera):
    """Compare every original input against the public preprocessing implementation."""
    import torch
    torch.set_num_threads(2)
    vendor_check()
    folder, out = folder.resolve(strict=True), destination(out)
    manifest = out / "pair.json"
    if manifest.exists():
        pair = c.read(manifest)
        require((pair["case"], pair["camera"], pair["input_folder"]) == (case, camera, str(folder)),
                "The preparation directory belongs to another window")
        validate_files(manifest, pair)
        return manifest
    rows = []
    for i in range(121):
        row = provenance(folder, case, camera, i)
        with Image.open(row["input_path"]) as image:
            require(image.format == "PNG" and image.mode == "RGB" and image.size == (480, 320),
                    "Expected RGB 480x320 candidate PNG")
            resized = prep.processed(image)
            prep.verify_native(image, resized)
        file = prep.save_checked(resized, out / "frames" / (row["key"] + ".png"))
        rows.append(dict(row, source=file, condition=file))
    pair = dict(route=ROUTE, case=case, camera=camera, input_folder=str(folder), code=code(),
                checkpoint_sha256=c.CHECKPOINT_SHA, anchor_raw=70, fps=10, frame_count=121,
                step_range=[0,120], lateral_offset_m=0.0, source_condition_pose_equal=True,
                time_basis="Simulation steps at dt=0.1 seconds from raw070. The exposure anchor stays fixed.",
                source_processing="S1 edited candidate RGB at each simulated world pose",
                condition_processing="Identical edited image, same camera and step",
                preprocess="public bilinear 480x320 to 832x555 then center crop at (0,38)",
                verified_native_preprocessing=121, rows=rows)
    validate_files(manifest, pair)
    c.write(manifest, pair)
    return manifest


def decode(video):
    # The first simulation steps may be stationary. Validate timestamps and bytes,
    # without asserting that every encoded image differs from all other frames.
    output = c.run_checked([c.ffmpeg_binary(), "-v", "error", "-nostdin", "-i", video,
                            "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                            "-f", "framehash", "-hash", "sha256", "pipe:1"],
                           capture_output=True, text=True, timeout=120).stdout.splitlines()
    require("#dimensions 0: 832x480" in output and "#tb 0: 1/10" in output, "Video canvas or time base")
    rows = [line.split(",") for line in output if line and not line.startswith("#")]
    require(len(rows) == 121, "Incomplete decoded video")
    for i, fields in enumerate(rows):
        require([int(x) for x in fields[:-1]] == [0, i, i, 1, 832 * 480 * 3]
                and len(fields[-1].strip()) == 64, "Bad decoded frame or timestamp")
    return [fields[-1].strip() for fields in rows]


def verify(out):
    proof = c.read(out / "complete.json")
    ident = proof["identity"]
    require(proof["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE" and ident["route"] == ROUTE
            and ident["code"] == code() and ident["seed"] == 0 and ident["offset_m"] == 0.0
            and ident["checkpoint_sha256"] == c.CHECKPOINT_SHA
            and len(proof["frames"]) == 121 and ident["steps"] == len(proof["calls"]),
            "Receipt mismatch")
    pair_path = Path(proof["pair_path"])
    require(c.sha(pair_path) == ident["pair_sha256"], "Pair changed")
    pair = c.read(pair_path)
    validate_protocol(pair)
    require(ident["case"] == pair["case"] and ident["camera"] == pair["camera"], "Wrong camera or case")
    for name in ("video", "scores", "encoded_latents", "checkpoint"):
        require(c.sha(proof[name]["path"]) == proof[name]["sha256"], "Changed artifact " + name)
    for i, row in enumerate(proof["frames"]):
        require(row["step"] == row["index"] == i and row["key"] == pair["rows"][i]["key"]
                and c.sha(row["path"]) == row["sha256"], "Changed frame")
        with Image.open(row["path"]) as im:
            require(im.size == (832,480) and im.mode == "RGB" and window.rgb_sha(im) == row["rgb_sha256"],
                    "Output pixel mismatch")
    require(decode(proof["video"]["path"]) == proof["video"]["independent_ffmpeg_decoded_rgb_sha256"],
            "Video decode mismatch")
    require(proof["real_cuda_sampling_seconds"] == sum(r["cuda_seconds"] for r in proof["calls"]) > 0,
            "Invalid CUDA timing")
    if proof["phase"] == "restore":
        before = Path(proof["cold_restore_from"]) / "complete.json"
        require(c.sha(before) == proof["cold_restore_receipt_sha256"]
                and proof["cold_restore_all_frame_hashes_equal"] is True
                and [r["rgb_sha256"] for r in c.read(before)["frames"]] ==
                    [r["rgb_sha256"] for r in proof["frames"]], "Cold replay differs")
    if proof["phase"] == "formal":
        require(ident["steps"] == 50, "Formal step count changed")
    return proof


def artifact(path):
    return dict(path=str(path), sha256=c.sha(path))


def run(pair_path, out, phase, steps=None, restore=None):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    vendor_check()
    from recamdriving.pipeline import PipelineConfig, ReCamDrivingPipeline
    from recamdriving.camera import build_lateral_camera_condition
    from recamdriving.video import save_video, inspect_video
    require(torch.cuda.is_available(), "A visible GPU is required for sampling")
    torch.set_num_threads(4)
    pair_path, out = pair_path.resolve(strict=True), destination(out)
    require(out != pair_path.parent and out != restore, "Use a separate output directory")
    pair = c.read(pair_path)
    validate_files(pair_path, pair)
    prior = verify(restore) if restore else None
    if phase == "restore":
        require(prior and prior["phase"] in ("formal", "smoke"), "Expected a completed source run")
        steps = prior["identity"]["steps"]
    require(phase in ("smoke", "formal", "restore") and (phase == "restore") == bool(prior)
            and steps in (1,12,50) and (phase != "formal" or steps == 50), "Invalid sampling phase")
    deps = c.dependency_identity()
    require(deps["vendor_commit"] == VENDOR_SHA and deps["vae_sha256"] == VAE_SHA, "ReCam or VAE changed")
    ident = dict(route=ROUTE, pair_sha256=c.sha(pair_path), case=pair["case"], camera=pair["camera"],
                 checkpoint_sha256=c.CHECKPOINT_SHA, anchor_raw=70, step_range=[0, 120],
                 steps=steps, seed=0, offset_m=0.0, dependencies=deps, code=code())
    if prior:
        require(prior["identity"] == ident, "Input, sampler or dependency differs from original run")
    replay_path = str(restore) if restore else None
    if (out / "complete.json").exists():
        proof = verify(out)
        require(proof["identity"] == ident and proof["phase"] == phase
                and proof["cold_restore_from"] == replay_path, "Output directory already used")
        return proof
    attempt = out / "attempts" / f"{time.time_ns()}_{os.getpid()}"
    attempt.mkdir(parents=True)
    hardware = c.hardware()
    c.write(attempt / "identity.json", dict(identity=ident, phase=phase, hardware=hardware, created=c.now()))
    started = time.monotonic()
    calls = []

    def progress(status):
        c.write(out / "progress.json", dict(status=status, phase=phase, attempt=str(attempt),
                steps_done=len(calls), steps_total=steps, cuda_seconds=sum(r["cuda_seconds"] for r in calls),
                elapsed_seconds=time.monotonic()-started, time=c.now()))

    progress("LOADING_MODEL")
    pipeline = ReCamDrivingPipeline.from_pretrained(deps["model"], vae_path=deps["vae"], device="cuda")
    camera = build_lateral_camera_condition(0.0, dtype=pipeline.dtype)
    require(torch.equal(camera, torch.eye(4, dtype=pipeline.dtype)[:3].reshape(1,12).expand(62,-1)),
            "Expected identity relative pose at zero offset")
    forward = pipeline.model.forward

    def observed(*args, **kwargs):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            value = forward(*args, **kwargs)
        require(torch.isfinite(value).all(), "Nonfinite DiT output")
        b.record()
        b.synchronize()
        calls.append(dict(step=len(calls)+1, cuda_seconds=a.elapsed_time(b)/1000,
                          peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        progress("DENOISING")
        return value

    pipeline.model.forward = observed
    with torch.inference_mode():
        if prior:
            progress("RESTORING_BOTH_INPUTS")
            saved = torch.load(prior["encoded_latents"]["path"], weights_only=True, map_location="cpu")
            require(saved["pair_sha256"] == ident["pair_sha256"], "Latent input binding mismatch")
            source = saved["source"].to("cuda", dtype=pipeline.dtype)
            condition = saved["condition"].to("cuda", dtype=pipeline.dtype)
            del saved
        else:
            progress("ENCODING_SOURCE")
            source = pipeline.encode_video(window.load_tensor(pair, "source"))
            progress("ENCODING_CONDITION")
            condition = pipeline.encode_video(window.load_tensor(pair, "condition"))
        for value in (source, condition):
            require(tuple(value.shape) == (1,16,31,60,104) and torch.isfinite(value).all(), "Bad VAE output")
        encoded = attempt / "encoded_latents.pt"
        torch.save(dict(source=source.cpu(), condition=condition.cpu(), pair_sha256=ident["pair_sha256"]), encoded)
        checkpoint = attempt / "checkpoint.json"
        c.write(checkpoint, dict(identity=ident, encoded_latents_sha256=c.sha(encoded),
                recovery="Reload released model and both VAE inputs, replay from fixed seed", sampler_midstep_resume=False))
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        images = pipeline.generate_from_latents(source, condition, 0.0,
                  config=PipelineConfig(num_inference_steps=steps, seed=0))
        end.record()
        end.synchronize()
        event_seconds = begin.elapsed_time(end)/1000
    require(len(calls) == steps and len(images) == 121, "Sampler output incomplete")
    progress("VALIDATING")
    frames, scores = [], []
    (attempt / "frames").mkdir()
    previous = None
    for i, image in enumerate(images):
        row = pair["rows"][i]
        require(image.size == (832,480) and image.mode == "RGB", "Bad ReCam RGB frame")
        rgb = np.asarray(image)
        digest = window.rgb_sha(rgb)
        require(digest != row["source"]["rgb_sha256"], "Output copied source")
        if prior:
            require(digest == prior["frames"][i]["rgb_sha256"], "Cold replay differs at " + row["key"])
        target = attempt / "frames" / (row["key"] + ".png")
        image.save(target, compress_level=3)
        frames.append(dict(index=i, step=i, key=row["key"], timestamp_s=row["timestamp_s"],
                           rgb_sha256=digest, **artifact(target)))
        with Image.open(row["source"]["path"]) as src:
            score = window.score_rgb(rgb, np.asarray(src))
        mae = None if previous is None else float(np.abs(rgb.astype("f") - previous).mean())
        scores.append(dict(step=i, vs_edited_input=score, temporal_rgb_mae=mae))
        previous = rgb.astype("f")
    score_path = attempt / "scores.json"
    c.write(score_path, dict(rows=scores, independent_test_set=False, source_is_condition=True))
    video = attempt / "result_10hz.mp4"
    save_video(images, video, fps=10)
    info = inspect_video(video)
    require((info.frame_count, info.width, info.height, info.fps) == (121,832,480,10), "Bad video metadata")
    decoded = decode(video)
    proof = dict(status="DYNAMIC_RECAM_WINDOW_COMPLETE", phase=phase, identity=ident, hardware=hardware,
                 pair_path=str(pair_path), attempt=str(attempt), frames=frames, finite_model_outputs=len(calls),
                 calls=calls, real_cuda_sampling_seconds=sum(r["cuda_seconds"] for r in calls),
                 native_pipeline_gpu_event_seconds=event_seconds, wall_seconds=time.monotonic()-started,
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(), encoded_latents=artifact(encoded),
                 checkpoint=artifact(checkpoint), scores=artifact(score_path),
                 video=dict(frames=121, fps=10, independent_ffmpeg_decoded_rgb_sha256=decoded, **artifact(video)),
                 cold_restore_from=replay_path, cold_restore_all_frame_hashes_equal=True if prior else None,
                 cold_restore_receipt_sha256=c.sha(restore / "complete.json") if restore else None,
                 optimizer_updates=0, changed_neural_layers=False, created=c.now())
    c.write(attempt / "complete.json", proof)
    verify(attempt)
    c.write(out / "complete.json", proof)
    progress("COMPLETE")
    return proof


def self_test():
    """No GPU calls, no torch import, no file generation or large model hashing."""
    on_server = OLD == c.ROOT
    if on_server:
        vendor_check()
    y, x = np.indices((320,480))
    frame = Image.fromarray(np.dstack((x % 256, y % 256, (x+y) % 256)).astype("uint8"))
    expected = frame.resize((832,555), Image.Resampling.BILINEAR).crop((0,38,832,518))
    require(window.rgb_sha(prep.processed(frame)) == window.rgb_sha(expected), "Preprocessing geometry")
    for case in CASES:
        for camera in CAMERAS:
            rows = []
            for i in range(121):
                d = dict(sha256="a"*64)
                stub = dict(key=key(case,i), checkpoint=c.CHECKPOINT_SHA, timestamp=i/10,
                            files={camera + "_candidate.png":d["sha256"]})
                receipt_check(stub, case, camera, i, d["sha256"])
                rows.append(dict(key=stub["key"], step=i, timestamp_s=i/10, camera=camera,
                                 source=d, condition=dict(d)))
            pair = dict(route=ROUTE, case=case, camera=camera, anchor_raw=70, checkpoint_sha256=c.CHECKPOINT_SHA,
                        lateral_offset_m=0, fps=10, frame_count=121, rows=rows, source_condition_pose_equal=True)
            validate_protocol(pair)
            for bad in (dict(pair, route="keep"), dict(pair, route="delete_a9_qwen"),
                        dict(pair, rows=rows[::-1]), dict(pair, rows=rows[:-1]),
                        dict(pair, rows=[dict(rows[0], condition={})]+rows[1:])):
                try:
                    validate_protocol(bad)
                except ValueError:
                    continue
                raise AssertionError("Bad protocol accepted")
    require("torch" not in sys.modules, "Self-test unexpectedly imported torch")
    return dict(route=ROUTE, synthetic_windows=6, rejected=30, helpers=PINS, checked_vendor=on_server,
                canvas=[832,480], native_preprocessing_tested=False, gpu_calls=0, files_written=0)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for frozen input checks")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    commands.add_parser("self-test")
    prep_cmd = commands.add_parser("prepare")
    prep_cmd.add_argument("folder", type=Path)
    prep_cmd.add_argument("output", type=Path)
    prep_cmd.add_argument("--case", choices=CASES, required=True)
    prep_cmd.add_argument("--camera", choices=CAMERAS, required=True)
    commands.add_parser("verify").add_argument("output", type=Path)
    for phase in ("smoke", "restore", "formal"):
        cmd = commands.add_parser(phase)
        cmd.add_argument("pair", type=Path)
        cmd.add_argument("output", type=Path)
        if phase == "restore":
            cmd.add_argument("--from", dest="prior", type=Path, required=True)
        elif phase == "smoke":
            cmd.add_argument("--steps", type=int, choices=(1,12,50), default=1)
    args = parser.parse_args()
    if args.phase == "self-test":
        print(json.dumps(self_test()))
        return
    if args.phase == "prepare":
        path = prepare(args.folder, args.output, args.case, args.camera)
        print(json.dumps(artifact(path)))
        return
    if args.phase == "verify":
        result = verify(args.output.resolve(strict=True))
    else:
        restore = args.prior.resolve(strict=True) if args.phase == "restore" else None
        result = run(args.pair, args.output, args.phase, getattr(args, "steps", 50), restore)
    print(json.dumps(dict(status=result["status"], phase=result["phase"],
                          cuda_seconds=result["real_cuda_sampling_seconds"],
                          receipt=artifact(args.output.resolve() / "complete.json"))))


if __name__ == "__main__":
    main()
