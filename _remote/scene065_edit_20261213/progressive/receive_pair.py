"""Receive the paired a3 audit and at most four new RGB composites.

python -B receive_pair.py --native-only
python -B receive_pair.py
python -B receive_pair.py --check          # no SSH or writes
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

from PIL import Image

import a3_pair as pair
from receive_gpu import BASE, OUT, PY, SSH
from schedule import CAM, MODEL, require, sha

RUN = "delete_a3_probe01"
OLD = {"front": 70, "front_right": 90}
NEW = {"front": ("q_front_pair", (80, 90)), "front_right": ("q_right_pair", (70, 80))}
SUCCESS = dict(primary=True, prediction=True, composite=True)


def fetch_receipt(native_only):
    remote = BASE.split("/gpu_runs/")[0]
    cmd = f"cd {remote} && {PY} -B a3_pair.py gpu_runs/{RUN}"
    return subprocess.check_output(SSH + [cmd + (" --native-only" if native_only else "")], timeout=300)


def fetch_png(cam, raw):
    folder, allowed = NEW[cam]
    require(raw in allowed, "Not an additional a3 frame")
    path = f"{BASE}{RUN}/{folder}/frames/raw{raw:03d}.png"
    return subprocess.check_output(SSH + [f"test ! -L {path} && head -c 1000001 -- {path}"], timeout=60)


def publish(path, data, check):
    """Atomically add an immutable file, never replace existing evidence."""
    require(not path.is_symlink(), str(path))
    if not path.exists() and not check:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    require(path.is_file() and path.read_bytes() == data, "Missing or conflicting file " + path.name)


def verify_native(doc, probe, media, native_only):
    raws = list(pair.RAWS)
    require(doc["verified"] is True and doc["case"] == probe["case"] == pair.CASE
            and doc["checkpoint"] == probe["checkpoint"] == MODEL and probe["verified"] and probe["probe"]
            and doc["run"] == RUN and doc["native_sha256"] == probe["native_sha256"]
            and doc["script"] == sha(Path(pair.__file__)) and not doc["recam"] and doc["training_updates"] == 0
            and doc["fixed_reference"] == pair.ref.q.FIXED and doc["native_pairs"] == raws
            and doc["qwen_pairs"] == ([] if native_only else raws)
            and doc["qwen_missing"] == (raws if native_only else [])
            and doc["all_pairs_complete"] is (not native_only)
            and doc["cold_calls"] == doc["qwen_calls"] == (0 if native_only else 6)
            and [r["raw"] for r in doc["pairs"]] == raws, "Invalid pair coverage or provenance")
    scene = pair.ref.adapter.check()
    require(doc["scene"] == scene["scene"] and doc["camera_fingerprint"] == scene["camera_fingerprint"]
            and doc["physical_tracks_sha256"] == scene["tracks_sha256"], "Scene mismatch")
    views = {(v["raw"], v["camera"]): v for v in pair.ref.adapter.source_views()}
    rows = {(r["raw"], r["camera"]): r for r in probe["rows"]}
    for record in doc["pairs"]:
        i = record["raw"]
        require(record["a3_active"] is False, "Actor not deleted")
        for cam in CAM:
            r, item = rows[i, cam], record[cam]
            source = views[i, "CAM_" + cam.upper()]
            require(record["frame_timestamp_us"] == source["frame_timestamp_us"]
                    and item["exposure_offset_ms"] == source["exposure_offset_ms"]
                    and abs(item["model_timestamp"] - source["model_timestamp"]) < 1e-7
                    and item["a3_pixels"] == r["a3_pixels"] == 0
                    and item["log_a3_pixels"] == r["log_a3_pixels"] and item["changed"] == r["changed"]
                    and (r["log_a3_pixels"] > 0) == (cam in pair.CAMS)
                    and ("qwen" in item) == (not native_only and cam in pair.CAMS), "Bad camera pair")
            for label, prefix, method in (("delete_a3", "", "native"), ("log", "log_", "log")):
                name = f"{label}_{cam}_{i:03d}.png"
                require(r[prefix+"file"] == name and not (media/name).is_symlink()
                        and item[method+"_sha256"] == r[prefix+"sha256"] == sha(media/name),
                        "Changed native image " + name)


def verify_png(data, row):
    require(0 < len(data) < 1_000_000 and hashlib.sha256(data).hexdigest() == row["sha256"],
            "Changed Qwen file " + row["file"])
    with Image.open(io.BytesIO(data)) as im:
        require(im.mode == "RGB" and im.size == (480, 320) and im.format == "PNG"
                and getattr(im, "n_frames", 1) == 1
                and hashlib.sha256(im.tobytes()).hexdigest() == row["rgb_sha256"],
                "Qwen RGB mismatch " + row["file"])


def camera(doc, cam, checks, media, pending, check):
    old = json.loads((checks/f"qwen_{cam}.json").read_bytes())
    folder, added = NEW[cam]
    group = doc["groups"][folder]
    require(group["camera"] == cam and group["requested"] == list(added), "Wrong pair group")
    rows, predictions, cold = [], {}, {}
    for record in doc["pairs"]:
        raw = record["raw"]
        key = f"raw{raw:03d}"
        item = record[cam]
        q = item["qwen"]
        name = f"delete_a3_{cam}_{raw:03d}_qwen.png"
        folder_name = pair.FOLDERS[cam][raw]
        require(q["file"] == name and q["source"] == f"{folder_name}/frames/{key}.png"
                and q["route"] == "static_c" and q["cold_checks"] == SUCCESS
                and q["seconds"] > 0 and q["cold_seconds"] > 0, "Wrong Qwen input or replay")
        path = media/name
        require(not path.is_symlink(), name)
        if path.exists():
            data = path.read_bytes()
        else:
            require(not check and raw in added, "Missing required local image " + name)
            data = pending[path] = fetch_png(cam, raw)
        verify_png(data, q)
        row = dict(raw=raw, file=name, sha256=q["sha256"], rgb_sha256=q["rgb_sha256"], route=q["route"])
        if raw == OLD[cam]:
            original = doc["groups"][folder_name]
            require(old["verified"] and old["case"] == pair.CASE and old["camera"] == cam
                    and old["checkpoint"] == MODEL and old["fixed_reference"] == doc["fixed_reference"]
                    and old["rows"] == [row] and old["source_sha256"] == item["native_sha256"]
                    and old["predictions"][key]["rgb_sha256"] == q["prediction_rgb_sha256"]
                    and old["proof_sha256"] == original["complete_sha256"]
                    and old["prepared_sha256"] == original["prepared_sha256"]
                    and old["cold_sha256"] == original["cold_sha256"]
                    and old["cold_checks"] == {key: SUCCESS}, "Original Qwen receipt mismatch")
            continue
        rows.append(dict(row, source_sha256=item["native_sha256"], primary_rgb_sha256=q["primary_rgb_sha256"]))
        predictions[key] = dict(steps=40, seconds=q["seconds"], rgb_sha256=q["prediction_rgb_sha256"])
        cold[key] = q["cold_checks"]
    require([r["raw"] for r in rows] == list(added), "Missing camera composites")
    return dict(pair.ref.HEADER, camera=cam, rows=rows, calls=len(rows), predictions=predictions,
                cold_checks=cold, proof_sha256=group["complete_sha256"], cold_sha256=group["cold_sha256"],
                prepared_sha256=group["prepared_sha256"], native_sha256=doc["native_sha256"],
                script=doc["script"], verified=True, recam=False, training_updates=0, human_verdict=None)


def receive(native_only=False, check=False):
    checks, media = OUT/"checks", (OUT/"media").resolve(strict=True)
    require(media.drive.upper() == "D:" and media.is_dir() and checks.is_dir(), "Expected D: media")
    target = checks/("a3_pair_native.json" if native_only else "a3_pair.json")
    payload = target.read_bytes() if check else fetch_receipt(native_only)
    require(0 < len(payload) < 32000, "Unexpected audit size")
    doc = json.loads(payload)
    require("rows" not in doc, "Summary cannot be a media manifest")
    probe = json.loads((checks/(RUN+".json")).read_bytes())
    verify_native(doc, probe, media, native_only)
    pending, manifests = {}, {}
    if not native_only:
        for cam in pair.CAMS:
            result = camera(doc, cam, checks, media, pending, check)
            manifests[checks/f"qwen_{cam}_pair.json"] = (
                json.dumps(result, sort_keys=True, indent=1, allow_nan=False)+"\n").encode()
    manifests[target] = payload
    for path, data in manifests.items():
        require(not path.is_symlink() and (not path.exists() or path.read_bytes() == data),
                "Previous receipt differs " + path.name)
    for path, data in list(pending.items()) + list(manifests.items()):
        publish(path, data, check)
    print(target.name, "native", doc["native_pairs"], "Qwen", doc["qwen_pairs"],
          "cold", doc["cold_calls"], "downloaded PNGs", len(pending))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--check", action="store_true", help="Use only local receipts and files")
    args = parser.parse_args()
    receive(args.native_only, args.check)
