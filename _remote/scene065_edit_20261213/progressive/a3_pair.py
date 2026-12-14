"""Read-only paired a3 audit. Print one JSON receipt only after all requested checks.

python -B a3_pair.py gpu_runs/delete_a3_probe01 --native-only
python -B a3_pair.py gpu_runs/delete_a3_probe01 --qwen 70 90
python -B a3_pair.py gpu_runs/delete_a3_probe01

Native checks always cover 70/80/90 and the left control. The default additionally
requires both camera-specific static C calls and their cold replays at all three
timestamps. No inference, image editing or file writes occur here.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import schedule as s
import gpu_review as review
import a3_reference as ref
from schedule import require, sha

RAWS = (70, 80, 90)
CAMS = ("front", "front_right")
CASE = "delete_a3"
FOLDERS = {"front": {70: "q_front", 80: "q_front_pair", 90: "q_front_pair"},
           "front_right": {70: "q_right_pair", 80: "q_right_pair", 90: "q_right"}}
read = review.read


def native(root):
    done, indices, _ = review.header(root)
    scene = ref.adapter.check()
    ready = read(s.CHECKS/"ready.json")
    require(done["case"] == CASE and done["probe"] and set(RAWS) <= set(indices)
            and scene == ready["binding"] and scene["scene"] == "waymo-val-065"
            and scene["checkpoint"] == s.MODEL and ref.CAMERAS == CAMS, "Unexpected scene or run")
    for name in ("capture.py", "schedule.py", "native_adapter.py", "a3_reference.py"):
        require(sha(s.HERE/name) == ready["files"][name], "Changed capture code " + name)
    tag = ref.adapter._catalog()["a3"]
    aliases = read(s.HERE.parent/"registry.json")["aliases"]
    tags = {k: aliases[k]["tag"] for k in ("a3", "a9", "a7", "a20")}
    require(tags["a3"] == tag, "Mismatched actor")
    views = {(r["raw"], r["camera"]): r for r in ref.adapter.source_views()}
    _, origins, fingerprint = ref.adapter.rig._bind(ref.adapter.rig._read(ref.adapter.CHECKS))
    require(fingerprint == scene["camera_fingerprint"] and len(views) == 597, "Incomplete camera table")
    plans = s.load()
    pairs = {}
    for raw in RAWS:
        state = plans[CASE][raw]
        require(state["a3_active"] is False and s.edit(plans, CASE, raw) == dict(
            delete="a3", ego_delta=[0.]*3, a9_delta=[0.]*3), "Non-isolated deletion")
        pairs[raw] = dict(raw=raw, frame_timestamp_us=state["timestamp_us"], a3_active=False)

    for cam in s.CAM:
        folder = root/"native"/CASE/cam
        binding = dict(case=CASE, camera=cam, checkpoint=s.MODEL, probe=True, pins=done["binding"])
        doc = read(folder/"complete.json")
        require(sha(folder/"complete.json") == done["receipts"][cam]
                and read(folder/"binding.json") == binding and doc == dict(binding, training=0, rows=doc["rows"])
                and [r["raw"] for r in doc["rows"]] == indices, "Foreign capture " + cam)
        for r in doc["rows"]:
            raw = r["raw"]
            if raw not in pairs:
                continue
            entry = folder/ref.c.key(raw)
            view = views[raw, "CAM_" + cam.upper()]
            pose = np.array(view["T_source_world_from_camera"], dtype=float)
            pose[:3, 3] += origins[raw]
            K = np.array(view["K"], dtype=float)
            K[:2, 2] -= .5
            require(view["frame_timestamp_us"] == pairs[raw]["frame_timestamp_us"]
                    and abs(view["model_timestamp"] - r["exposure"]) < 1e-7
                    and np.allclose(r["camera"], pose, rtol=0, atol=1e-8)
                    and np.allclose(r["K"], K, rtol=0, atol=1e-8), "Wrong raw, exposure or pose")
            metrics, _ = review.frame(entry, r, s.edit(plans, CASE, raw), cam in CAMS, tags, None)
            before = metrics["log_a3_pixels"]
            require(metrics["a3_pixels"] == 0 and (before > 0) == (cam in CAMS)
                    and (metrics["changed"] > 0) == (cam in CAMS)
                    and (plans[CASE][raw]["a3_before_xyxy_px"][cam] is not None) == (cam in CAMS),
                    "Unexpected a3 visibility " + str(entry))
            item = dict(log_a3_pixels=before, a3_pixels=0, changed=metrics["changed"],
                        exposure_offset_ms=view["exposure_offset_ms"], model_timestamp=r["exposure"],
                        log_sha256=r["files"]["base.png"], native_sha256=r["files"]["native.png"],
                        receipt_sha256=sha(entry/"receipt.json"))
            if cam in CAMS:
                _, layers = ref.validate_layers(entry, r, tag)
                require(layers is not None, "Missing independent static input")
                item.update(layers_sha256=r["files"]["layers.npz"], closure=r["closure"],
                            static_rgb_sha256=ref.q.pixel_sha(ref.rgb8(layers["static_rgb"])))
            pairs[raw][cam] = item
    for pair in pairs.values():
        a, b = (pair[c] for c in CAMS)
        pair["right_minus_front_ms"] = b["exposure_offset_ms"] - a["exposure_offset_ms"]
        require(all(a[k] != b[k] for k in ("native_sha256", "static_rgb_sha256", "layers_sha256")),
                "Duplicated camera input")
    return scene, pairs


def verify_group(root, name, cam, raws, pairs):
    out = root/name
    source = root/"native"/CASE/cam
    proof = read(out/"prepared.json")
    require(not out.is_symlink() and proof["source"] == str(source) and proof["camera"] == cam
            and proof["run_sha256"] == sha(root/"complete.json") and not proof["imports"]
            and set(raws) <= set(proof["raws"]) <= {i for i in RAWS if FOLDERS[cam][i] == name},
            "Wrong run, camera or raw selection in " + name)
    replay = read(out/"replay.json")
    cold = Path(replay["cold"])
    require(cold.resolve() == cold and cold.parent == out/"replays"
            and read(cold/"prepared.json")["source"] == str(source)
            and not (cold/"replay.json").exists(), "Foreign cold replay")
    # finish reconstructs both manifests, RGB inputs, effective calls, visible
    # contributions and both composites, and rechecks the cold comparison.
    result = ref.finish(out)
    again = read(cold/"complete.json")
    require(result["case"] == CASE and result["camera"] == cam and result["checkpoint"] == s.MODEL
            and result["fixed_reference"] == ref.q.FIXED and result["seed"] == 42
            and result["num_inference_steps"] == 40 and result["training_updates"] == 0
            and result["calls"] == len(proof["raws"]) and again["calls"] == replay["calls"]
            and replay["cold_sha256"] == sha(cold/"complete.json"), "Bad Qwen receipts")
    jobs = {j["raw"]: j for j in read(out/"manifest.json")["jobs"]}
    rows = {r["raw"]: r for r in result["rows"]}
    for raw in raws:
        key = ref.c.key(raw)
        row = rows[raw]
        item = pairs[raw][cam]
        job = jobs[raw]
        pin = job["new_source_binding"]
        expect = dict(primary=True, prediction=True, composite=True)
        require(replay["checks"].get(key) == expect, "Missing exact cold replay " + name + "/" + key)
        require(row["route"] == "static_c" and row["file"] == "frames/"+key+".png"
                and job["layer"] == "static" and job["group"] == "C"
                and pin["camera"] == cam and pin["raw"] == raw and pin["case"] == CASE
                and pin["timestamp"] == item["model_timestamp"] and pin["checkpoint_sha256"] == s.MODEL
                and pin["receipt_sha256"] == item["receipt_sha256"]
                and pin["native_layers_sha256"] == item["layers_sha256"]
                and pin["static_rgb_sha256"] == item["static_rgb_sha256"]
                and pin["fixed_reference_sha256"] == ref.q.FIXED, "Crossed camera or static input")
        pred, rerun = result["predictions"][key], again["predictions"][key]
        require(all(p["steps"] == 40 and p["seconds"] > 0 and p["peak_reserved_gib"] > 0
                    for p in (pred, rerun)) and pred["rgb_sha256"] == rerun["rgb_sha256"],
                "Missing real Qwen sampling or divergent replay")
        item["qwen"] = dict(file=f"{CASE}_{cam}_{raw:03d}_qwen.png",
                            source=name+"/"+row["file"], sha256=row["sha256"], rgb_sha256=row["rgb_sha256"],
                            route=row["route"], primary_rgb_sha256=pin["primary_rgb_sha256"],
                            prediction_rgb_sha256=pred["rgb_sha256"], cold_checks=replay["checks"][key],
                            seconds=pred["seconds"], cold_seconds=rerun["seconds"])
    return dict(camera=cam, requested=raws, complete_sha256=sha(out/"complete.json"),
                cold_sha256=sha(out/"replay.json"), prepared_sha256=sha(out/"prepared.json"))


def audit(root, requested=RAWS):
    root = Path(root).resolve(strict=True)
    requested = tuple(requested)
    require(requested in ((), (70, 90), RAWS), "Use --native-only, --qwen 70 90 or all three pairs")
    scene, pairs = native(root)
    groups = {}
    for cam in CAMS:
        for name in sorted({FOLDERS[cam][raw] for raw in requested}):
            raws = [i for i in requested if FOLDERS[cam][i] == name]
            groups[name] = verify_group(root, name, cam, raws, pairs)
    predictions = [pairs[i][cam]["qwen"] for i in requested for cam in CAMS]
    for field in ("primary_rgb_sha256", "prediction_rgb_sha256", "rgb_sha256"):
        require(len({p[field] for p in predictions}) == len(predictions), "Repeated Qwen " + field)
    return dict(case=CASE, checkpoint=s.MODEL, scene=scene["scene"], run=root.name, verified=True,
                native_sha256=sha(root/"complete.json"), native_pairs=list(RAWS), qwen_pairs=list(requested),
                qwen_missing=[r for r in RAWS if r not in requested], all_pairs_complete=requested == RAWS,
                physical_tracks_sha256=scene["tracks_sha256"], camera_fingerprint=scene["camera_fingerprint"],
                pairs=list(pairs.values()), groups=groups, fixed_reference=ref.q.FIXED,
                qwen_calls=len(predictions), cold_calls=len(predictions), training_updates=0,
                recam=False, human_verdict=None, script=sha(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--native-only", action="store_true")
    options.add_argument("--qwen", nargs="+", type=int, default=RAWS)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, () if args.native_only else args.qwen), sort_keys=True, allow_nan=False))
