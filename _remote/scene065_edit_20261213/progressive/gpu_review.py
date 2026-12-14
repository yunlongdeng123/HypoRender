"""CPU review of a completed progressive capture. No CUDA or large exports.

python -Bu gpu_review.py gpu_runs/ID [--baseline]
python -Bu gpu_review.py /local/copied/review --check [--report receipt.json]
"""
import argparse
import importlib.util
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

import schedule as s
from schedule import CAM, CHECKS, HERE, MODEL, require


def codec(width, height):
    # Isolate the shared encoder's geometry for native and ReCam videos.
    spec = importlib.util.spec_from_file_location("clips", HERE.parent / "ego/clips.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.W, module.H = width, height
    return module


CLIPS = {"native": codec(480, 320), "recam": codec(832, 480)}
native = CLIPS["native"]
read, save, sha = native.load, native.store, native.file_sha
KEYS = {case: list(frames) for cases, frames in s.GROUPS.values() for case in cases}


def image(path, mode="RGB", size=(480, 320)):
    with Image.open(path) as im:
        require(im.format == "PNG" and im.size == size and im.mode in mode.split("/")
                and getattr(im, "n_frames", 1) == 1, str(path))
        return np.asarray(im)


def mae(a, b):
    return None if b is None else float(np.abs(a.astype("i2") - b).mean())


def header(root):
    done = read(root/"complete.json")
    pin = read(root/"binding.json")
    case, probe = pin["case"], pin["probe"]
    require(case in KEYS and isinstance(probe, bool), "Unknown capture")
    indices = KEYS[case] if probe else list(range(199))
    ready = read(CHECKS/"ready.json")
    require(pin["ready"] == sha(CHECKS/"ready.json") and ready["verified"]
            and ready["checkpoint"] == MODEL and all(ready["checks"][n] == sha(CHECKS/(n+".json"))
            for n in ("longitudinal", "lateral")), "Changed control plans")
    require(done == dict(case=case, verified=True, probe=probe, checkpoint=MODEL,
            binding=sha(root/"binding.json"), receipts=done["receipts"], training=0, images=3*len(indices))
            and set(done["receipts"]) == set(CAM), "Incomplete native capture")
    status = read(root/"status.json")
    require(status["state"] == "native_verified" and status["receipt"] == sha(root/"complete.json"),
            "Native review before completion")
    prior = {}
    if probe:
        require(pin["previous"] is None, "Unexpected prior capture")
    else:
        previous = next((p for p in root.parent.glob("*/complete.json") if sha(p) == pin["previous"]), None)
        require(previous is not None, "Missing reviewed probe")
        doc = read(previous)
        require(doc["case"] == case and doc["verified"] and doc["probe"]
                and doc["checkpoint"] == MODEL, "Wrong probe")
        for cam in CAM:
            path = previous.parent/"native"/case/cam/"complete.json"
            require(sha(path) == doc["receipts"][cam], "Changed probe")
            prior[cam] = {r["raw"]: r for r in read(path)["rows"]}
            require(list(prior[cam]) == KEYS[case], "Missing probe frames")
    return done, indices, prior


def frame(entry, row, op, layers, tags, prev):
    edit = dict(actor="a3", remove=True) if op["delete"] else op
    files = row["files"]
    names = {"base.png", "native.png", "owner.png", "base_owner.png"}
    if layers:
        names.update(("static.png", "layers.npz"))
        require(0 <= row["closure"] < 1e-5, "Layer closure")
    require(read(entry/"receipt.json") == row and row["gold_error"] == 0 and row["edit"] == edit
            and set(files) == names and all(sha(entry/n) == files[n] for n in names),
            "Invalid recovery point " + str(entry))
    pose, K = np.asarray(row["camera"]), np.asarray(row["K"])
    require(pose.shape == (4, 4) and K.shape == (3, 3) and np.isfinite(pose).all()
            and np.isfinite(K).all() and np.isfinite(row["exposure"]), "Camera metadata")
    base, rgb = image(entry/"base.png"), image(entry/"native.png")
    owner, old = (image(entry/n, "L/I;16/I") for n in ("owner.png", "base_owner.png"))
    changed = int(np.any(rgb != base, axis=2).sum())
    require(native.sha(base.tobytes()) == row["base"] and native.sha(rgb.tobytes()) == row["rgb"]
            and changed == row["changed"], "RGB receipt mismatch")
    if not op["delete"] and not any(op["a9_delta"] + op["ego_delta"]):
        require(changed == row["shadow_effect"] == 0 and np.array_equal(owner, old), "Zero edit drift")
    if op["delete"]:
        require(not (owner == tags["a3"]).any(), "Deleted actor remains")
    metrics = dict(raw=row["raw"], changed=changed, shadow_changes=row["shadow_effect"],
                   owner_changes=int(np.count_nonzero(old != owner)), mae_vs_log=mae(rgb, base),
                   mae_prev=mae(rgb, prev), closure=row["closure"])
    for alias, tag in tags.items():
        for prefix, key, arr in (("log_", "source", old), ("", "target", owner)):
            n = row[key][str(tag)]["n"]
            require(0 <= n <= int(np.count_nonzero(arr == tag)), "Invalid owner visibility")
            metrics[prefix + alias + "_pixels"] = n
    return metrics, rgb


def recam(root, case, rows):
    import recam_stage as stage
    # The shared window validator defaults to the earlier single-camera cases.
    stage.configure()
    pin = stage.binding(root)
    require(pin == read(root/"recam_binding.json"), "Changed ReCam inputs")
    stage.gate_check(root, pin, "finish")
    require(read(root/"recam_review_finish.json") == dict(previous=sha(root/"recam_first.json"),
            reviewed=True), "Missing first-window review")
    gate = sha(root/"gate.json")
    path = root/"outputs"/case/"front.json"
    joined = read(path)
    complete = read(root/"recam_complete.json")
    windows, formal = {}, {}
    for start in (0, 78):
        proof, formal[str(start)] = stage.receipt(root, pin, "formal", start, 0)
        windows[start] = proof["frames"]
    require(complete == dict(verified=True, gate=gate, joined=sha(path), case=case, formal=formal,
            formal_steps=100, front_frames=199, training_updates=0, offline_only=True, human_verdict=None),
            "ReCam receipt mismatch")

    def load(start, i):
        r = windows[start][i-start]
        png = Path(r["path"])
        arr = image(png, size=(832, 480))
        require(sha(png) == r["sha256"] and native.sha(arr.tobytes()) == r["rgb_sha256"],
                "Changed formal frame " + str(png))
        return arr

    overlap, sources, selected = [], [], []
    prev = None
    for i, row in enumerate(rows):
        start = 0 if i < 99 else 78
        rgb = load(start, i)
        if 78 <= i <= 120:
            overlap.append(mae(rgb, load(78-start, i)))
        r = windows[start][i-start]
        selected.append(dict(raw=i, path=r["path"], sha256=r["sha256"]))
        sources.append((Path(r["path"]), r["sha256"]))
        row["recam_mae_prev"] = mae(rgb, prev)
        prev = rgb
    seam = dict(first_of_second=99, overlap_mae=overlap, before_mae=rows[98]["recam_mae_prev"],
                cut_mae=rows[99]["recam_mae_prev"], after_mae=rows[100]["recam_mae_prev"])
    require(joined == dict(checkpoint=MODEL, case=case, fps=10, camera="front", gate=gate,
            rows=selected, **seam), "ReCam overlap, seam or frame selection changed")
    return sources, dict(gate=gate, formal=formal, cuda_smoke_s=read(root/"gate.json")["cuda_seconds"], **seam)


def build(root, baseline=False, ffmpeg=None):
    done, indices, prior = header(root)
    case, probe = done["case"], done["probe"]
    plans = s.load()
    aliases = read(HERE.parent/"registry.json")["aliases"]
    tags = {a: aliases[a]["tag"] for a in ("a3", "a9", "a20", "a7")}
    out = root/"review"
    out.mkdir(exist_ok=True)
    rows, sources = [], {}
    doc = dict(case=case, probe=probe, checkpoint=MODEL, frames=len(indices), fps=10, rows=rows, videos=[],
               native_sha256=sha(root/"complete.json"), baseline=probe or baseline, recam=False,
               probe_replay_matches=0, training=0, human_verdict=None, visibility_alpha_threshold=0.15)
    for k, cam in enumerate(CAM):
        folder = root/"native"/case/cam
        meta = dict(case=case, camera=cam, checkpoint=MODEL, probe=probe, pins=done["binding"])
        data = read(folder/"complete.json")
        require(sha(folder/"complete.json") == done["receipts"][cam] and read(folder/"binding.json") == meta
                and data == dict(meta, rows=data["rows"], training=0)
                and [r["raw"] for r in data["rows"]] == indices, "Incomplete " + cam)
        prev = None
        for r in data["rows"]:
            i = r["raw"]
            entry = folder/f"raw{i:03d}"
            op = s.edit(plans, case, i)
            layers = bool(op["delete"] and k != 0 and i in KEYS[case])
            metrics, prev = frame(entry, r, op, layers, tags, None if probe else prev)
            metrics["camera"] = cam
            if not probe and i in KEYS[case]:
                earlier = prior[cam][i]
                require(all(r[n] == earlier[n] for n in ("edit", "rgb", "base", "source", "target",
                        "camera", "K", "exposure", "shadow_effect")), "Probe replay mismatch " + str(entry))
                doc["probe_replay_matches"] += 1
            for name, prefix, src in ((case, "", "native.png"), ("log", "log_", "base.png")):
                digest = r["files"][src]
                if probe:
                    target = out/s.name(name, i, k)
                    shutil.copyfile(entry/src, target)
                    require(sha(target) == digest, "PNG copy mismatch")
                    metrics[prefix+"file"], metrics[prefix+"sha256"] = target.name, digest
                elif name == case or baseline:
                    sources.setdefault((name, cam, "native"), []).append((entry/src, digest))
            rows.append(metrics)
        print("verified", case, cam, len(indices), flush=True)
    if (root/"recam_complete.json").exists():
        require(not probe, "ReCam cannot be a sparse probe")
        front = [r for r in rows if r["camera"] == "front"]
        sources[case, "front", "recam"], doc["windows"] = recam(root, case, front)
        doc["recam"] = True
    if sources:
        exe = native.ffmpeg_path(ffmpeg)
        doc["ffmpeg"] = native.ffmpeg_version(exe)
        for (name, cam, method), files in sources.items():
            v = CLIPS[method].encode(exe, out, f"{name}_{cam}_{method}", [name], {name: files})
            v.pop("panels")
            v.update(case=name, camera=cam, method=method, input_rgb_sha256=v["input_rgb_sha256"][0])
            doc["videos"].append(v)
    doc["verified"] = True
    save(out/"review.json", doc)
    return doc


def check(out, ffmpeg=None):
    doc = read(out/"review.json")
    case = doc["case"]
    probe = doc["probe"]
    indices = KEYS[case] if probe else list(range(199))
    require(doc["verified"] and doc["checkpoint"] == MODEL and doc["fps"] == 10
            and doc["frames"] == len(indices) and [(r["camera"], r["raw"]) for r in doc["rows"]]
            == [(cam, i) for cam in CAM for i in indices], "Invalid review metadata")
    expected = set()
    if probe:
        require(doc["baseline"] and not doc["recam"], "Invalid sparse review")
        for r in doc["rows"]:
            for prefix, name in (("", case), ("log_", "log")):
                path = out/s.name(name, r["raw"], CAM.index(r["camera"]))
                require(path.name == r[prefix+"file"] and sha(path) == r[prefix+"sha256"], str(path))
                image(path)
    else:
        exe = native.ffmpeg_path(ffmpeg)
        expected.update((name, cam, "native") for name in ([case, "log"] if doc["baseline"] else [case])
                        for cam in CAM)
        if doc["recam"]:
            expected.add((case, "front", "recam"))
    decoded = {}
    for video in doc["videos"]:
        key = video["case"], video["camera"], video["method"]
        require(key in expected, "Invalid video set")
        expected.remove(key)
        path = out/("_".join(key)+".mp4")
        lib = CLIPS[key[2]]
        require(path.name == video["file"] and sha(path) == video["sha256"]
                and path.stat().st_size == video["bytes"] and video["frames"] == 199 and video["fps"] == 10
                and (video["width"], video["height"]) == (lib.W, lib.H), str(path))
        report = lib.decode(exe, path, lib.W)
        require(report["decoded_yuv_sha256"] == video["decoded_yuv_sha256"], "Changed YUV decode")
        report["rgb_exact"] = report["decoded_rgb_sha256"] == video["decoded_rgb_sha256"]
        decoded[path.name] = report
    require(not expected, "Missing videos")
    return dict(case=case, verified=True, review_sha256=sha(out/"review.json"), decoded=decoded,
                pngs=6*len(indices) if probe else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--baseline", action="store_true", help="Also encode three original GPU views")
    p.add_argument("--check", action="store_true", help="Verify a copied review directory offline")
    p.add_argument("--report", type=Path, help="Optional local verification receipt")
    p.add_argument("--ffmpeg")
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    if args.check:
        result = check(root, args.ffmpeg)
        if args.report:
            save(args.report, result)
        print(result)
    else:
        result = build(root, args.baseline, args.ffmpeg)
        print(root/"review/review.json", result["case"], len(result["rows"]), len(result["videos"]))
