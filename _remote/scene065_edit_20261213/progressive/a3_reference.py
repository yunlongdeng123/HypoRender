"""Manual sparse static C probe for deleted a3. Keep each camera in a separate run.

python -Bu a3_reference.py audit [--rehash]
python -Bu a3_reference.py prepare ROOT/native/delete_a3/front OUT [--raw 70 90]
python -Bu a3_reference.py infer OUT [--limit 1] [--rehash]
python -Bu a3_reference.py replay OUT [--limit 1]
python -Bu a3_reference.py compose OUT
python -Bu a3_reference.py verify OUT

Only infer and replay launch the frozen model. The primary image and composition
are always from the same raw and camera. The second input is the original fixed
road reference for both cameras. No front prediction is transferred to the right.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

import native_adapter as adapter
from schedule import GROUPS
import road_c as c
from road_c import pixels, q, read, require, rgb8, save, sha
import gpu_queue

CASE = "delete_a3"
RAWS = list(GROUPS["delete"][1])
CAMERAS = ("front", "front_right")
HEADER = dict(c.HEADER, case=CASE, probe=True)


def templates():
    prior, _, ref = q.recipe()
    jobs = {}
    for raw in RAWS:
        matches = [j for j in prior["jobs"] if j["raw"] == raw and j["layer"] == "static"]
        require(len(matches) == 1 and matches[0]["group"] == "C" and not matches[0]["bypass"],
                "No original static C call for " + c.key(raw))
        jobs[raw] = matches[0]
    return prior, ref, jobs


def audit(rehash=False):
    """Read pinned metadata and optionally stream the original model hashes."""
    binding = adapter.check()
    _, ref, jobs = templates()
    require(q.QPY.is_file() and sha(ref) == q.FIXED and q.SHA == adapter.g.MODEL,
            "Missing fixed-reference environment")
    return dict(HEADER, binding=binding, cameras=CAMERAS, raws=sorted(jobs),
                model=q.verify_model(rehash), training=0, gpu_calls=0)


def validate_layers(entry, row, tag):
    """Prove the native pair, independent static input and visible colour sum."""
    base = pixels(entry / "base.png", "RGB")
    image = pixels(entry / "native.png", "RGB")
    was = pixels(entry / "base_owner.png", "L") == tag
    owner = pixels(entry / "owner.png", "L")
    n = row["source"][str(tag)]["n"]
    require(not (owner == tag).any() and row["target"][str(tag)]["n"] == 0
            and type(n) is int and 0 <= n <= int(was.sum())
            and row["base"] == q.pixel_sha(base) and row["rgb"] == q.pixel_sha(image)
            and row["changed"] == int(np.any(base != image, axis=-1).sum()), "Wrong native pair")
    if not n:
        return image, None
    require({"layers.npz", "static.png"} <= row["files"].keys() and 0 <= row["closure"] < 1e-5,
            "Missing independent layer")
    scalar = ("static_alpha", "static_visible", "alpha")
    colors = ("static_rgb", "rgb_linear", "static_contribution", "other", "environment")
    with np.load(entry / "layers.npz", allow_pickle=False) as z:
        layers = {k: z[k] for k in scalar + colors}
    for name, value in layers.items():
        require(value.dtype == np.float32 and np.isfinite(value).all()
                and value.shape == ((320, 480) if name in scalar else (320, 480, 3)),
                "Bad layer " + name)
    v, a, alpha = (layers[k] for k in ("static_visible", "static_alpha", "alpha"))
    joint = layers["environment"] + layers["other"] + layers["static_contribution"]
    require(np.max(abs(joint - layers["rgb_linear"])) < 1e-5
            and np.array_equal(rgb8(layers["rgb_linear"]), image)
            and np.array_equal(rgb8(layers["static_rgb"]), pixels(entry / "static.png", "RGB"))
            and 0 <= alpha.min() <= alpha.max() < 1.0002 and a.max() < 1.0002
            and (v-alpha).max() < 1e-5, "Invalid visible contributions")
    c.visible_transfer(layers, np.zeros_like(joint))
    return image, layers


def inputs(folder, out, raws=None, write=False):
    """Build or reconstruct the same manifest, validating each image at source."""
    camera = folder.name
    tag = adapter._catalog()["a3"]
    binding, complete = (read(folder / f) for f in ("binding.json", "complete.json"))
    root = folder.parents[2]
    run = read(root / "complete.json")
    require(camera in CAMERAS and folder.parent.name == CASE and folder.parents[1].name == "native"
            and run["case"] == CASE and run["checkpoint"] == q.SHA and run["verified"] is True
            and run["probe"] is True and run["training"] == 0
            and run["binding"] == binding["pins"] == sha(root / "binding.json")
            and run["receipts"][camera] == sha(folder / "complete.json")
            and binding["camera"] == camera and binding["case"] == CASE
            and binding["checkpoint"] == q.SHA == adapter.g.MODEL and binding["probe"] is True
            and all(complete[k] == v for k, v in binding.items()) and complete["training"] == 0
            and [r["raw"] for r in complete["rows"]] == RAWS, "Unexpected a3 probe")
    if raws is None:
        raws = RAWS
    require(raws and len(raws) == len(set(raws)) and set(raws) <= set(RAWS), "Bad probe selection")
    rows = [r for r in complete["rows"] if r["raw"] in raws]
    _, origins, fingerprint = adapter.rig._bind(adapter.rig._read(adapter.CHECKS))
    views = adapter.source_views()
    require(adapter.g.camera_fingerprint(views) == fingerprint, "Changed camera table")
    table = {r["raw"]: r for r in views if r["camera"] == "CAM_" + camera.upper()}
    prior, ref, jobs = templates()
    manifest = {k: deepcopy(prior[k]) for k in c.OPTIONS}
    manifest.update(checkpoint_sha256=q.SHA, history_disabled=True, compose_after_prediction=False,
                    references={"static": "fixed_road.png"}, jobs=[])
    if write:
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(ref, out / "fixed_road.png")
    require(sha(out / "fixed_road.png") == q.FIXED, "Changed fixed reference")
    receipts = {}
    for row in rows:
        raw = row["raw"]
        name = c.key(raw)
        entry, view = folder / name, table[raw]
        pose = np.array(view["T_source_world_from_camera"], float)
        pose[:3, 3] += origins[raw]
        K = np.array(view["K"], float)
        K[:2, 2] -= .5
        require(read(entry / "receipt.json") == row and row["edit"] == dict(actor="a3", remove=True)
                and row["gold_error"] == 0 and abs(row["exposure"] - view["model_timestamp"]) < 1e-7
                and np.shape(row["camera"]) == (4, 4) and np.shape(row["K"]) == (3, 3)
                and np.allclose(row["camera"], pose, atol=1e-8, rtol=0)
                and np.allclose(row["K"], K, atol=1e-8, rtol=0), "Foreign exposure " + name)
        require({"base.png", "native.png", "base_owner.png", "owner.png"} <= row["files"].keys()
                and all(Path(k).name == k and sha(entry / k) == v for k, v in row["files"].items()),
                "Changed native files " + name)
        receipts[name] = sha(entry / "receipt.json")
        _, layers = validate_layers(entry, row, tag)
        if layers is None:
            continue
        static = rgb8(layers["static_rgb"])
        primary = out / "assets" / name / "static_model.png"
        image = np.asarray(Image.fromarray(static).resize((1536, 1024), q.RESIZE))
        if write:
            q.png(primary, image)
        with Image.open(primary) as saved:
            require(saved.mode == "RGB" and np.array_equal(np.asarray(saved), image),
                    "Primary image mismatch " + name)
        job = deepcopy(jobs[raw])
        job.update(window=name, primary=primary.relative_to(out).as_posix(),
                   output=f"predictions/{name}/static.png", bypass=None,
                   new_source_binding=dict(case=CASE, camera=camera, raw=raw,
                       timestamp=row["exposure"], checkpoint_sha256=q.SHA,
                       static_rgb_sha256=q.pixel_sha(static), primary_sha256=sha(primary),
                       primary_rgb_sha256=q.pixel_sha(image), fixed_reference_sha256=q.FIXED,
                       native_layers_sha256=row["files"]["layers.npz"], receipt_sha256=receipts[name]))
        manifest["jobs"].append(job)
    if write:
        save(out / "manifest.json", manifest)
    require(manifest == read(out / "manifest.json"), "Changed static C manifest")
    proof = dict(HEADER, camera=camera, source=str(folder), source_sha256=sha(folder / "complete.json"),
                 run_sha256=sha(root / "complete.json"),
                 binding_sha256=sha(folder / "binding.json"), manifest_sha256=sha(out / "manifest.json"),
                 receipts=receipts, raws=[r["raw"] for r in rows], imports={},
                 code={p.name: sha(p) for p in (Path(__file__), Path(adapter.__file__),
                       Path(c.__file__), Path(q.__file__), q.HERE / "qwen_surface.py")})
    if write:
        save(out / "prepared.json", proof)
    require(proof == read(out / "prepared.json"), "Changed probe or implementation")
    return proof, manifest, rows


def prepare(folder, out, raws=None):
    proof, manifest, _ = inputs(folder.resolve(), out.resolve(), raws, True)
    return dict(camera=proof["camera"], raws=proof["raws"], eligible=len(manifest["jobs"]))


def checked(out):
    proof = read(out / "prepared.json")
    return inputs(Path(proof["source"]), out, proof["raws"])


def _launch(out, count, rehash):
    with (q.R / "queue/gpu.lock").open("rb") as lease:
        gpu_queue.lock(lease)
        hardware = gpu_queue.device(idle=True)
        save(out / "hardware" / f"{time.time_ns()}.json", hardware)
        c.launch(out, count, rehash)


def infer(out, limit=6, rehash=False):
    require(limit > 0, "Need a positive limit")
    proof, manifest, _ = checked(out)
    before = c.inventory(out, manifest, proof)
    path = out / "predictions.json"
    pin = sha(out / "prepared.json")
    if path.exists():
        prev = read(path)
        require(prev["prepared_sha256"] == pin and
                all(before.get(k) == v for k, v in prev["completed"].items()),
                "Previous prediction changed")
    count = min(limit, len(manifest["jobs"]) - len(before))
    if count:
        _launch(out, count, rehash)
    done = c.inventory(out, manifest, proof)
    require(len(done) == len(before) + count and all(done.get(k) == v for k, v in before.items()),
            "Unexpected inference count")
    doc = dict(prepared_sha256=pin, completed=done, complete=len(done) == len(manifest["jobs"]))
    if not path.exists() or read(path) != doc:
        save(path, doc)
    return dict(completed=len(done), complete=doc["complete"], new_calls=count)


def composite(out, proof, row, job):
    entry = Path(proof["source"]) / c.key(row["raw"])
    image, layers = validate_layers(entry, row, adapter._catalog()["a3"])
    require((layers is None) == (job is None), "Prediction roster mismatch")
    if job is None:
        return image
    delta = c.aligned_delta(q.rgb(out / job["output"]), q.rgb(out / job["primary"]))
    full, _ = c.visible_transfer(layers, delta)
    result = rgb8(full)
    hidden = layers["static_visible"] == 0
    require(np.isfinite(full).all() and np.array_equal(result[hidden], image[hidden]),
            "Correction leaked into opaque foreground")
    return result


def _results(out):
    proof, manifest, rows = checked(out)
    done = c.inventory(out, manifest, proof)
    require(read(out / "predictions.json") == dict(prepared_sha256=sha(out / "prepared.json"),
            completed=done, complete=len(done) == len(manifest["jobs"])), "Stale predictions")
    return proof, {j["raw"]: j for j in manifest["jobs"]}, rows, done


def finish(out, write=False):
    proof, jobs, rows, done = _results(out)
    require(len(done) == len(jobs), "Incomplete predictions")
    results = []
    for row in rows:
        raw = row["raw"]
        image = composite(out, proof, row, jobs.get(raw))
        path = out / "frames" / (c.key(raw) + ".png")
        if write and not path.exists():
            q.png(path, image)
        require(np.array_equal(pixels(path, "RGB"), image), "Changed composite")
        results.append(dict(raw=raw, route="static_c" if raw in jobs else "native_no_dominant_a3",
                    file=path.relative_to(out).as_posix(), sha256=sha(path), rgb_sha256=q.pixel_sha(image)))
    doc = dict(HEADER, camera=proof["camera"], rows=results, predictions=done, calls=len(done),
               prepared_sha256=sha(out / "prepared.json"), predictions_sha256=sha(out / "predictions.json"),
               seconds=sum(p["seconds"] for p in done.values()), human_verdict=None,
               training_updates=0, recam=False, method="native + W/alpha * BOX(Qwen - primary)")
    if write and not (out / "complete.json").exists():
        save(out / "complete.json", doc)
    require(doc == read(out / "complete.json"), "Modified completion receipt")
    if (out / "replay.json").is_file():
        compare(out, Path(read(out / "replay.json")["cold"]), False)
    return doc


def compare(out, cold, write):
    proof, jobs, rows, done = _results(out)
    require(cold.parent == out / "replays", "Cold run outside probe")
    again = finish(cold)
    require(again["camera"] == proof["camera"] and again["calls"], "Wrong replay camera")
    old = {row["raw"]: row for row in rows}
    checks = {}
    for row in again["rows"]:
        raw = row["raw"]
        name = c.key(raw)
        require(name in done and name in again["predictions"], "Missing original prediction")
        checks[name] = dict(primary=sha(out / jobs[raw]["primary"]) == sha(cold / jobs[raw]["primary"]),
                            prediction=done[name]["rgb_sha256"] == again["predictions"][name]["rgb_sha256"],
                            composite=q.pixel_sha(composite(out, proof, old[raw], jobs[raw])) == row["rgb_sha256"])
    doc = dict(cold=str(cold), checks=checks, seconds=again["seconds"], calls=len(checks),
               prepared_sha256=sha(out / "prepared.json"), cold_sha256=sha(cold / "complete.json"))
    if write:
        save(cold / "comparison.json", doc)
    require(all(all(v.values()) for v in checks.values()), "Cold replay diverged")
    if write:
        save(out / "replay.json", doc)
    require(read(out / "replay.json") == read(cold / "comparison.json") == doc, "Replay proof changed")
    return doc


def replay(out, limit=1):
    proof, _, rows, done = _results(out)
    raws = [r["raw"] for r in rows if c.key(r["raw"]) in done][:limit]
    require(limit > 0 and raws, "No predictions available for replay")
    cold = out / "replays" / str(time.time_ns())
    prepare(Path(proof["source"]), cold, raws)
    infer(cold, limit)
    finish(cold, True)
    return compare(out, cold, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("audit", "prepare", "infer", "compose", "verify", "replay"):
        cmd = modes.add_parser(mode)
        if mode == "prepare":
            cmd.add_argument("native", type=Path)
            cmd.add_argument("--raw", type=int, nargs="+")
        if mode != "audit":
            cmd.add_argument("out", type=Path)
        if mode in ("infer", "audit"):
            cmd.add_argument("--rehash", action="store_true")
        if mode in ("infer", "replay"):
            cmd.add_argument("--limit", type=int, default=1 if mode == "replay" else len(RAWS))
    a = parser.parse_args()
    if a.mode == "audit":
        return audit(a.rehash)
    out = a.out.resolve()
    if a.mode == "prepare":
        return prepare(a.native, out, a.raw)
    if a.mode == "infer":
        return infer(out, a.limit, a.rehash)
    if a.mode == "replay":
        return replay(out, a.limit)
    doc = finish(out, a.mode == "compose")
    return dict(camera=doc["camera"], frames=len(doc["rows"]), calls=doc["calls"], verified=True)


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True))
