"""A7 removal on the original physical exposures with frozen static C.

drivingeditor/bin/python -Bu single/road_c.py prepare NATIVE/front OUT [--raw 0 20] [--reuse PROBE]
drivingeditor/bin/python -Bu single/road_c.py infer OUT [--limit 2] [--rehash]
drivingeditor/bin/python -Bu single/road_c.py compose OUT
drivingeditor/bin/python -Bu single/road_c.py verify OUT
drivingeditor/bin/python -Bu single/road_c.py replay OUT [--limit 1]

Only infer and replay invoke the frozen Qwen interpreter. Output frames/ uses
the original full-image residual transport. local/ is a separate comparison.
"""
import argparse
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gpu_eval"))
import qwen_probe as q
from qwen_surface import aligned_delta, require, rgb8, visible_transfer
from scene import CAMS, NAMES, read, save, sha

OPTIONS = ("seed", "num_inference_steps", "sampling", "model_recipe")
HEADER = dict(case="a7_delete", checkpoint=q.SHA, seed=42, num_inference_steps=40,
              fixed_reference=q.FIXED, original_manifest=q.FROZEN, reference_camera="front")
PROBE = [0, 20, 50, 70, 103, 119, 150, 198]


def key(raw):
    return f"raw{raw:03d}"


def source(folder, raws):
    metadata = read(folder / "binding.json")
    doc = read(folder / "complete.json")
    rows = doc["rows"]
    require(metadata["case"] == HEADER["case"] and metadata["checkpoint"] == q.SHA
            and metadata["camera"] in CAMS and NAMES["a7"] == 8 and doc["training"] == 0
            and all(doc[k] == v for k, v in metadata.items()), "Wrong 35K capture")
    ids = [r["raw"] for r in rows]
    require(ids == (PROBE if doc["probe"] else list(range(199))), "Incomplete source sequence")
    if raws is None:
        raws = ids
    require(raws and len(raws) == len(set(raws)) and set(raws) <= set(ids), "Bad exposure selection")
    selected = [r for r in rows if r["raw"] in raws]
    for row in selected:
        entry = folder / key(row["raw"])
        require(read(entry / "receipt.json") == row and row["edit"] == dict(actor="a7", remove=True)
                and row["gold_error"] == 0 and row["target"]["8"]["n"] == 0
                and np.isfinite(row["exposure"]), "Foreign capture "+str(entry))
        require({"base.png", "native.png", "base_owner.png", "owner.png"} <= row["files"].keys(),
                "Missing native comparison")
        if row["source"]["8"]["n"]:
            require({"layers.npz", "static.png"} <= row["files"].keys()
                    and 0 <= row["closure"] < 1e-5, "Missing static layers "+str(entry))
        for name, digest in row["files"].items():
            require(Path(name).name == name and sha(entry/name) == digest, "Changed input "+str(entry/name))
    return metadata["camera"], selected


def pixels(path, mode):
    with Image.open(path) as im:
        require(im.size == (480, 320) and im.mode == mode, "Unexpected capture format "+str(path))
        return np.array(im)


def arrays(entry, row):
    native = pixels(entry / "native.png", "RGB")
    base = pixels(entry / "base.png", "RGB")
    was = pixels(entry / "base_owner.png", "L") == 8
    owner = pixels(entry / "owner.png", "L")
    require(not (owner == 8).any() and int(was.sum()) >= row["source"]["8"]["n"] >= 0
            and q.pixel_sha(native) == row["rgb"] and q.pixel_sha(base) == row["base"]
            and np.any(base != native, axis=-1).sum() == row["changed"], "Native pair mismatch")
    if not row["source"]["8"]["n"]:
        return native, was, owner, None
    with np.load(entry / "layers.npz", allow_pickle=False) as f:
        layers = {k:f[k] for k in ("rgb_linear", "static_alpha", "static_visible", "alpha")}
    for name, a in layers.items():
        require(a.dtype == np.float32 and np.isfinite(a).all()
                and a.shape == ((320, 480, 3) if name == "rgb_linear" else (320, 480)),
                "Invalid layer "+name)
    w, alpha = layers["static_visible"], layers["alpha"]
    require(np.array_equal(rgb8(layers["rgb_linear"]), native)
            and (w-alpha).max() < 1e-5 and 0 <= alpha.min() <= alpha.max() < 1.0002,
            "Bad native RGB or visible weights")
    return native, was, owner, layers


def manifest(folder, out, camera, rows, write):
    prior, _, ref = q.recipe()
    m = {k:copy.deepcopy(prior[k]) for k in OPTIONS}
    m.update(checkpoint_sha256=q.SHA, history_disabled=True, compose_after_prediction=False,
             references={"static":"fixed_road.png"}, jobs=[])
    reference = out / m["references"]["static"]
    if write:
        shutil.copyfile(ref, reference)
    require(sha(reference) == q.FIXED and reference.read_bytes() == ref.read_bytes(),
            "Reference changed")
    for row in rows:
        raw = row["raw"]
        name = key(raw)
        entry = folder / name
        if not row["source"]["8"]["n"]:
            continue
        jobs = [j for j in prior["jobs"] if j["raw"] == raw and j["layer"] == "static"]
        require(len(jobs) == 1 and jobs[0]["group"] == "C" and not jobs[0]["bypass"],
                "Missing frozen C recipe for "+name)
        static = pixels(entry/"static.png", "RGB")
        primary = out / "assets" / name / "static_model.png"
        image = np.asarray(Image.fromarray(static).resize((1536, 1024), q.RESIZE))
        if write:
            q.png(primary, image)
        with Image.open(primary) as im:
            require(im.mode == "RGB" and np.array_equal(np.asarray(im), image),
                    "Foreign primary "+name)
        job = copy.deepcopy(jobs[0])
        job.update(window=name, primary=primary.relative_to(out).as_posix(),
                   output=f"predictions/{name}/static.png", bypass=None,
                   new_source_binding=dict(case=HEADER["case"], camera=camera, raw=raw,
                       timestamp=row["exposure"], checkpoint_sha256=q.SHA,
                       static_rgb_sha256=q.pixel_sha(static), primary_sha256=sha(primary),
                       primary_rgb_sha256=q.pixel_sha(image), fixed_reference_sha256=q.FIXED))
        m["jobs"].append(job)
    return m


def proof(folder, out, camera, rows):
    return dict(HEADER, camera=camera, source=str(folder), source_sha256=sha(folder/"complete.json"),
                binding_sha256=sha(folder/"binding.json"), manifest_sha256=sha(out/"manifest.json"),
                receipts={key(r["raw"]):sha(folder/key(r["raw"])/"receipt.json") for r in rows},
                raws=[r["raw"] for r in rows], code={p.name:sha(p) for p in
                    [Path(__file__), q.HERE/"qwen_probe.py", q.HERE/"qwen_surface.py"]})


def checked(out):
    b = read(out/"prepared.json")
    folder = Path(b["source"])
    camera, rows = source(folder, b["raws"])
    m = manifest(folder, out, camera, rows, False)
    require(m == read(out/"manifest.json") and b == dict(proof(folder, out, camera, rows),
            imports=b["imports"]), "Changed inputs or recipe")
    return b, m, rows


def prediction(out, m, job):
    rec, rgb = q.prediction(out, m, job)
    path = out/job["output"]
    meta = rec["effective_call"]["actual_image_metadata"]
    require(meta[0] == dict(size=[1536,1024], mode="RGB") and len(meta) == 2
            and rec["runtime"]["versions"] == m["model_recipe"]["runtime"]
            and len(rec["condition_vae"]) >= 2 and all(t["shape"][1] == 4 for t in rec["condition_vae"])
            and rgb.shape == (1024, 1536, 3), "Prediction receipt mismatch")
    return dict(png_sha256=sha(path), record_sha256=sha(path.with_suffix(".json")),
                rgb_sha256=q.pixel_sha(rgb), seconds=rec["seconds"],
                peak_reserved_gib=rec["peak_reserved_gib"], steps=rec["num_steps"])


def inventory(out, m, b):
    done = {}
    for j in m["jobs"]:
        path = out / j["output"]
        if path.exists() or path.with_suffix(".json").exists():
            done[j["window"]] = prediction(out, m, j)
    for name, item in b["imports"].items():
        require(done.get(name) == item["prediction"], "Imported prediction changed "+name)
    return done


def prepare(folder, out, raws=None, reuse=()):
    camera, rows = source(folder, raws)
    out.mkdir(parents=True, exist_ok=False)
    m = manifest(folder, out, camera, rows, True)
    save(out/"manifest.json", m)
    imported = {}
    for donor in reuse:
        other = finish(donor, False)
        prior = read(donor/"manifest.json")
        require(other["camera"] == camera and all(m[k] == prior[k] for k in OPTIONS)
                and (out/"fixed_road.png").read_bytes() == (donor/"fixed_road.png").read_bytes(),
                "Incompatible probe")
        for j in m["jobs"]:
            name = j["window"]
            if name in imported or j not in prior["jobs"]:
                continue
            require((out/j["primary"]).read_bytes() == (donor/j["primary"]).read_bytes(),
                    "Probe input mismatch "+name)
            path = Path(j["output"])
            (out/path).parent.mkdir(parents=True)
            for p in (path, path.with_suffix(".json")):
                shutil.copyfile(donor/p, out/p)
            item = prediction(out, m, j)
            require(item == other["predictions"][name], "Probe output mismatch "+name)
            imported[name] = dict(source=str(donor), complete_sha256=sha(donor/"complete.json"), prediction=item)
    save(out/"prepared.json", dict(proof(folder, out, camera, rows), imports=imported))
    print("A7_PREPARED", camera, "frames", len(rows), "eligible", len(m["jobs"]),
          "reused", len(imported), "pending", len(m["jobs"])-len(imported), flush=True)


def launch(out, limit, rehash):
    meta = q.verify_model(rehash)
    runtime = q.J/"S1_qwen_probe_20261201"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [q.CODE, runtime/"compat", runtime/"runtime"])),
               HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd = [str(q.QPY), "-Bu", "-m", "motion_proj.worldsim_v9.reference_inference", "--run", str(out),
           "--group", "C", "--limit", str(limit), "--model", str(q.MODEL),
           "--model-receipt", str(q.MODEL/"download_receipt_20261201.json"), "--cap-gib", "27"]
    session = out/"sessions"/str(time.time_ns())
    save(session/"start.json", dict(meta, command=cmd, prepared_sha256=sha(out/"prepared.json")))
    subprocess.run(cmd+["--dry-run"], cwd=out, env=env, check=True)
    subprocess.run(cmd, cwd=out, env=env, check=True)
    save(session/"end.json", dict(exit_code=0, dry_run_sha256=sha(out/"checks/C_dry_run.json")))


def infer(out, limit=199, rehash=False):
    require(limit > 0, "Positive new-call limit required")
    b, m, _ = checked(out)
    before = inventory(out, m, b)
    receipt = out/"predictions.json"
    if receipt.exists():
        prev = read(receipt)
        require(prev["prepared_sha256"] == sha(out/"prepared.json")
                and all(before.get(k) == v for k, v in prev["completed"].items()),
                "Prior inference changed")
    count = min(limit, len(m["jobs"])-len(before))
    if count:
        launch(out, count, rehash)
    done = inventory(out, m, b) if count else before
    require(len(done) == len(before)+count and all(done.get(k) == v for k, v in before.items()),
            "Unexpected sampling count")
    save(receipt, dict(prepared_sha256=sha(out/"prepared.json"), completed=done,
                       complete=len(done) == len(m["jobs"]), new_calls=len(done)-len(b["imports"])))
    print("A7_PREDICTIONS", len(done), "/", len(m["jobs"]), "new_this_invocation", count, flush=True)


def compose_frame(out, entry, row, job):
    native, was, owner, layers = arrays(entry, row)
    if job is None:
        require(layers is None, "Visible frame without prediction")
        return native, native, dict(changed_pixels=0, local_changed_pixels=0, local_support_pixels=0,
                                   local_protected_changes=0, full_protected_changes=0)
    delta = aligned_delta(q.rgb(out/job["output"]), q.rgb(out/job["primary"]))
    full, _ = visible_transfer(layers, delta)
    require(np.isfinite(full).all(), "Non-finite composite")
    full = rgb8(full)
    w = layers["static_visible"]
    protected = (owner != 0) | (layers["alpha"]-w > .01)
    support = was & ~protected & (w > 0)
    local = np.where(support[..., None], full, native)
    changed = np.any(full != native, axis=-1)
    limited = np.any(local != native, axis=-1)
    require(not (limited & (~support | protected)).any() and not (changed & (w == 0)).any(),
            "Visibility support violation")
    return full, local, dict(changed_pixels=int(changed.sum()), local_changed_pixels=int(limited.sum()),
            local_support_pixels=int(support.sum()), local_protected_changes=int((limited & protected).sum()),
            full_protected_changes=int((changed & protected).sum()))


def finish(out, write=True):
    b, m, rows = checked(out)
    done = inventory(out, m, b)
    receipt = read(out/"predictions.json")
    jobs = {j["raw"]:j for j in m["jobs"]}
    require(receipt["complete"] and done == receipt["completed"] and len(done) == len(jobs)
            and receipt["prepared_sha256"] == sha(out/"prepared.json"), "Incomplete predictions")
    reports = []
    for row in rows:
        raw = row["raw"]
        name = key(raw)
        job = jobs.get(raw)
        entry = Path(b["source"])/name
        full, local, stats = compose_frame(out, entry, row, job)
        paths = ["frames/"+name+".png", "local/"+name+".png"]
        for path, image in zip(paths, (full, local)):
            target = out/path
            if write and not target.exists():
                q.png(target, image)
            require(np.array_equal(pixels(target, "RGB"), image), "Edited image mismatch "+path)
        route = ("native_no_dominant_a7" if job is None else
                 "static_c_probe" if name in b["imports"] else "static_c")
        reports.append(dict(raw=raw, exposure=row["exposure"], source_pixels=row["source"]["8"]["n"],
                    source_box=row["source"]["8"]["box"], native_rgb_sha256=row["rgb"],
                    native_changed_pixels=row["changed"], shadow_effect=row["shadow_effect"],
                    route=route, file=paths[0], sha256=sha(out/paths[0]), rgb_sha256=q.pixel_sha(full),
                    local=paths[1], local_sha256=sha(out/paths[1]), local_rgb_sha256=q.pixel_sha(local), **stats))
    new = [v for k,v in done.items() if k not in b["imports"]]
    doc = dict(HEADER, camera=b["camera"], frame_count=len(rows), eligible=len(jobs),
               calls=len(new), reused=len(b["imports"]), native_only=len(rows)-len(jobs),
               seconds=sum(v["seconds"] for v in new), training_updates=0, recam=False,
               full_sequence=b["raws"] == list(range(199)), source_sha256=b["source_sha256"],
               prepared_sha256=sha(out/"prepared.json"), predictions_sha256=sha(out/"predictions.json"),
               visibility="capture source owner == 8 and joint alpha > 0.15, not float A7 coverage",
               method="edited joint RGB + static W/alpha * BOX(Qwen - primary)",
               local_rule="source owner 8, target owner 0, W>0 and target dynamic contribution <=0.01",
               predictions=done, rows=reports, human_verdict=None)
    if write and not (out/"complete.json").exists():
        save(out/"complete.json", doc)
    require(read(out/"complete.json") == doc, "Changed completion receipt")
    print("A7_VERIFIED", b["camera"], len(rows), "calls", len(new), "reused", len(b["imports"]),
          "native", len(rows)-len(jobs), flush=True)
    return doc


def replay(out, limit=1):
    original = finish(out, False)
    raws = [r["raw"] for r in original["rows"] if r["source_pixels"]][:limit]
    require(limit > 0 and raws, "No visible frame to replay")
    cold = out/"replays"/str(time.time_ns())
    prepare(Path(read(out/"prepared.json")["source"]), cold, raws)
    infer(cold, limit)
    again = finish(cold)
    checks = {}
    for old in original["rows"]:
        if old["raw"] not in raws:
            continue
        name = key(old["raw"])
        new = next(r for r in again["rows"] if r["raw"] == old["raw"])
        a, b = original["predictions"][name], again["predictions"][name]
        checks[name] = dict(primary=sha(out/"assets"/name/"static_model.png") ==
                                    sha(cold/"assets"/name/"static_model.png"),
                            prediction=a["png_sha256"] == b["png_sha256"],
                            prediction_rgb=a["rgb_sha256"] == b["rgb_sha256"],
                            full=old["sha256"] == new["sha256"], local=old["local_sha256"] == new["local_sha256"])
    doc = dict(checks=checks, cold=str(cold), calls=len(raws), seconds=again["seconds"],
               original_sha256=sha(out/"complete.json"), cold_sha256=sha(cold/"complete.json"))
    save(cold/"comparison.json", doc)
    require(all(all(v.values()) for v in checks.values()), "Cold replay diverged")
    save(out/"replay.json", doc)
    print("A7_COLD_MATCH", checks, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prepare", "infer", "compose", "verify", "replay"):
        sub = commands.add_parser(mode)
        if mode == "prepare":
            sub.add_argument("native", type=Path)
            sub.add_argument("--raw", nargs="+", type=int)
            sub.add_argument("--reuse", nargs="+", type=Path, default=[])
        sub.add_argument("out", type=Path)
        if mode in ("infer", "replay"):
            sub.add_argument("--limit", type=int, default=1 if mode == "replay" else 199)
        if mode == "infer":
            sub.add_argument("--rehash", action="store_true")
    a = parser.parse_args()
    out = a.out.resolve()
    if a.mode == "prepare":
        prepare(a.native.resolve(), out, a.raw, [p.resolve() for p in a.reuse])
    elif a.mode == "infer":
        infer(out, a.limit, a.rehash)
    elif a.mode == "replay":
        replay(out, a.limit)
    else:
        finish(out, a.mode == "compose")


if __name__ == "__main__":
    main()
