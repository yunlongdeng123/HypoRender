"""Evaluate two archived policies through S1's three calibrated cameras."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from geometry import BRANCHES, CAMS, STEPS, TAGS, TRACK, Geometry, check, read, sha
from sensor import render_view, restore


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def write_frame(out, image, rel):
    path = out / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.%d" % os.getpid())
    Image.fromarray(image).save(tmp, format="PNG", compress_level=2)
    with Image.open(tmp) as f:
        check(f.mode == "RGB" and np.array_equal(np.asarray(f), image), "PNG round trip failed")
    if path.exists():
        check(sha(tmp) == sha(path), "Nonidentical prior image, use another output path")
        tmp.unlink()
    else:
        tmp.replace(path)
    return dict(path=rel, sha256=sha(path), rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())


@contextmanager
def inference(opt, g, doc):
    if opt.check_only:
        yield None
        return
    import fcntl
    with (opt.job / "exclusive.lock").open("r") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        b, receipt = restore(g, opt.checkpoint, opt.out, opt.expected_step)
        doc["checkpoint"] = receipt
        import torch
        with torch.no_grad():
            yield b
        doc["peak_bytes_allocated"] = int(torch.cuda.max_memory_allocated())
        doc["peak_bytes_reserved"] = int(torch.cuda.max_memory_reserved())


def state_record(g, branch, step):
    frame = g.frames[branch][step]
    raw = frame["raw"]
    src = g.poses[raw]
    rendered = set(frame["others"]) & set(g.rev)
    return dict(branch=branch, step=step, raw=raw, t=frame["t"], timestamp_us=frame["map_timestamp"],
                body_pose_source=src, body_pose_measured=src in g.measured, phase_reused=raw != src,
                other_rendered=len(rendered), other_without_asset=len(frame["others"])-len(rendered),
                views={})


def check_sequence(doc, g):
    rendered = doc["mode"] == "s1_native"
    rows = doc["rows"]
    audit = dict(branches={}, max_error=g.error, paired=[])
    cameras = doc["cameras"]
    for branch in BRANCHES:
        subset = [row for row in rows if row["branch"] == branch]
        check([row["step"] for row in subset] == list(STEPS[doc["stage"]]), "Wrong frame count")
        check(all(set(row["views"]) == set(cameras) for row in subset), "Missing camera")
        sequence = {}
        for name in cameras:
            views = [row["views"][name] for row in subset]
            clocks = np.array([v["model_timestamp"] for v in views])
            check(np.all(np.diff(clocks) > 0), "Non-monotonic exposure clock")
            stats = dict(frames=len(views), endpoint_clamps=sum(v["endpoint_clamped"] for v in views))
            if rendered:
                stats["distinct_rgb"] = len({v["rgb_sha256"] for v in views})
                stats["max_root_error_m"] = max(v["max_root_error_m"] for v in views)
                stats["max_projection_error_px"] = max(v["max_projection_error_px"] for v in views)
                stats["actors"] = {}
                for key in TAGS:
                    obs = [v["actors"][key] for v in views]
                    stats["actors"][key] = dict(
                        in_frame=sum(a["box"] is not None for a in obs),
                        visible=sum(a["visible_pixels"] > 0 for a in obs),
                        occluded=sum(a["isolated_mass"] >= 1. and a["visible_fraction"] < .1 for a in obs),
                        excess_max=max(a["max_excess"] for a in obs),
                        outside_fraction_max=max((a["outside_box_fraction"] for a in obs
                                                  if a["visible_mass"] >= 1.), default=None))
                    if doc["stage"] != "four":
                        uv = np.asarray([a["center_uv"] for a in obs if a["center_uv"] is not None])
                        if len(uv) == len(obs):
                            stats["actors"][key]["max_center_step_px"] = float(
                                np.linalg.norm(np.diff(uv, axis=0), axis=1).max())
            sequence[name] = stats
        audit["branches"][branch] = sequence
    for step in STEPS[doc["stage"]]:
        a, b = [next(row for row in rows if row["step"] == step and row["branch"] == branch)
                for branch in BRANCHES]
        for name in cameras:
            x, y = a["views"][name], b["views"][name]
            check(x["K"] == y["K"] and x["model_timestamp"] == y["model_timestamp"]
                  and x["actors"]["ped31"]["world_box"] == y["actors"]["ped31"]["world_box"],
                  "Pose/control mismatch")
            if name == "observer":
                check(x["world_camera"] == y["world_camera"], "Observer changed")
        same = [name for name in cameras if rendered and
                a["views"][name]["rgb_sha256"] == b["views"][name]["rgb_sha256"]]
        if step == 0 and rendered:
            check(same == cameras, "First state RGB mismatch")
        audit["paired"].append(dict(step=step, raw=step+70, equal_rgb=same if rendered else None))
    return audit


def run(opt):
    started = time.perf_counter()
    g = Geometry(opt.job, opt.states, opt.scale)
    names = list(CAMS) + (["observer"] if opt.observer else [])
    out = opt.out
    out.mkdir(parents=True, exist_ok=True)
    binding = dict(mode="projection_only" if opt.check_only else "s1_native",
                   stage=opt.stage, cameras=names, calibration_cameras=list(CAMS),
                   scale=opt.scale, inputs=g.bindings, width=g.width, height=g.height,
                   source={p: sha(Path(__file__).with_name(p))
                           for p in ("render_pair.py", "geometry.py", "sensor.py")},
                   checkpoint_digest=None if opt.check_only else read(str(opt.checkpoint)+".json")["sha256"])
    if (out / "binding.json").exists():
        check(opt.resume and read(out / "binding.json") == binding, "Output exists or binding changed")
    else:
        check(not list(out.iterdir()), "Output must be a new directory")
        save(out / "binding.json", binding)
    doc = dict(binding, fps=10, track_ids=TRACK, pair_sha256=g.bindings["states"], three_camera_delivery=False,
               rgb_processing="no diffusion", human_review=None, rows=[])
    current = set(g.frames["plain"][0]["others"])
    doc["other_tracks_rendered"] = sorted(current & set(g.rev))
    doc["other_tracks_without_asset"] = sorted(current - set(g.rev))
    doc["vehicle_tracks_not_in_world"] = sorted(set(g.rev) - current - set(TRACK.values()))
    with inference(opt, g, doc) as bundle:
        for step in STEPS[opt.stage]:
            for branch in BRANCHES:
                row = state_record(g, branch, step)
                raw = row["raw"]
                receipt = out / "records" / branch / ("raw%03d.json" % raw)
                if opt.resume and receipt.exists():
                    row = read(receipt)
                    check(row["raw"] == raw and row["step"] == step and row["branch"] == branch,
                          "Wrong frame receipt")
                    if bundle is not None:
                        check(all(sha(out / v["path"]) == v["sha256"] for v in row["views"].values()),
                              "Changed PNG")
                else:
                    for name in names:
                        actor, T, K, meta = g.exposure(branch, step, name)
                        if bundle is not None:
                            audit = opt.stage == "four" and name in ("front", "observer")
                            image = render_view(bundle, g, branch, raw, name, actor, T, K, meta, audit)
                            rel = "%s/%s/raw%03d.png" % (branch, name, raw)
                            meta.update(write_frame(out, image, rel))
                            if opt.stage == "four" and branch == "plain" and name in ("front", "observer"):
                                from copy import deepcopy
                                original = bundle.args.neg_fov
                                try:
                                    bundle.args.neg_fov = False
                                    alt = render_view(bundle, g, branch, raw, name, actor, T, K, deepcopy(meta), False)
                                    write_frame(out, alt, "ablation/" + rel)
                                finally:
                                    bundle.args.neg_fov = original
                        row["views"][name] = meta
                    save(receipt, row)
                doc["rows"].append(row)
                print("FRAME", branch, raw, len(doc["rows"]), flush=True)
    doc["checks"] = check_sequence(doc, g)
    doc["seconds"] = time.perf_counter() - started
    save(out / "manifest.json", doc)
    save(out / "checks.json", dict(doc["checks"], stage=opt.stage, mode=doc["mode"],
                                   manifest_sha256=sha(out / "manifest.json"), inputs=doc["inputs"],
                                   checkpoint=doc.get("checkpoint"), seconds=doc["seconds"]))
    print("DONE", out, len(doc["rows"]), doc["seconds"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--states", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=STEPS, required=True)
    ap.add_argument("--scale", type=int, choices=(1, 2), default=1)
    ap.add_argument("--observer", action="store_true", help="Diagnostic off-rig camera")
    ap.add_argument("--resume", action="store_true", help="Verify and continue interrupted output")
    ap.add_argument("--expected-step", default=35000, type=int)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--check-only", action="store_true")
    opt = ap.parse_args()
    opt.job = opt.job.resolve(strict=True)
    opt.states = opt.states.resolve(strict=True)
    if opt.checkpoint:
        opt.checkpoint = opt.checkpoint.resolve(strict=True)
    opt.out = opt.out.resolve()
    check(opt.job not in opt.out.parents or opt.job / "runtime" not in opt.out.parents,
          "Keep renderer output outside training runtime")
    run(opt)


if __name__ == "__main__":
    main()
