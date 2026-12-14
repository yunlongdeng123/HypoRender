"""Offline front ReCam. Each command ends at a manual inspection boundary.

In the ReCam environment, after the CPU previews, run recam_stage.py audit.
Then pin the resulting preprocessing.json SHA-256 as ready.json.preprocessing.
After a verified 199-frame native capture, in the controller environment run
recam_stage.py smoke gpu_runs/ID --reviewed, then first, then finish. Review
the preceding outputs before each command. No automatic queue registration.
"""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from PIL import Image

import schedule
from schedule import HERE, CHECKS, MODEL, require

sys.path[:0] = [str(HERE.parent / "ego"), str(HERE.parent / "single"), str(HERE.parent)]
import gpu_experiment as parent
import window as sampler
from gpu_experiment import q, sha, save, read

ROUTE = "scene065_progressive_native_front_v1"
CASES = tuple(k for group in ("creep", "park", "side") for k in schedule.GROUPS[group][0])
PREP = CHECKS / "preprocessing.json"
READY = CHECKS / "ready.json"
PHASES = ("smoke", "first", "finish")


def order(case):
    require(case in CASES, "Only motion cases are eligible. a3 deletion needs the fixed-reference stage")
    # Inspect actual movement in the first window, including late a9 starts.
    return (78, 0) if case.startswith("creep") else (0, 78)


def code():
    return dict(parent=sampler.parent_code(), single=sha(sampler.__file__), controller=sha(parent.__file__),
                driver=sha(q.__file__), progressive=sha(__file__), schedule=sha(schedule.__file__),
                native=sha(HERE / "native_adapter.py"))


def configure():
    # Only mutate the isolated worker's in-memory allow-list.
    require(__debug__ and MODEL == q.SHA == sampler.c.CHECKPOINT_SHA and "delete_a3" not in CASES,
            "Unexpected release or disabled verification")
    sampler.ROUTE, sampler.CASES, sampler.code = ROUTE, CASES, code


def evidence():
    return {key: sha(CHECKS / (key + ".json")) for key in ("longitudinal", "lateral", "preview")}


def audit():
    """CPU-only stream through the released resize/crop. No model construction."""
    import torch
    torch.set_num_threads(1)
    sampler.vendor_check()
    deps = sampler.c.dependency_identity()
    require(deps["vendor_commit"] == sampler.VENDOR_SHA and deps["vae_sha256"] == sampler.VAE_SHA,
            "ReCam dependencies changed")
    plans = schedule.load()
    src = read(CHECKS / "preview.json")
    pins = evidence()
    require(src["verified"] and not src["gpu"] and src["checkpoint"] == MODEL
            and all(src["pins"][k] == pins[k] for k in ("lateral", "longitudinal"))
            and src["pins"]["schedule"] == code()["schedule"], "CPU previews not verified")
    expected = [schedule.name(key, raw, k) for k in range(3)
                for raw, keys in schedule.schedule().items() for key in keys]
    require([x["file"] for x in src["rows"]] == expected and set(CASES) <= set(plans), "Preview order")
    trace = {}
    for row in src["rows"]:
        key = row["case"]
        require(row["file"] == schedule.name(key, row["raw"], schedule.CAM.index(row["camera"])),
                "Wrong preview labels")
        if key == "delete_a3":
            continue
        path = HERE / "media" / row["file"]
        require((key in CASES or key == "log") and sha(path) == row["sha256"], "Changed preview")
        with Image.open(path) as im:
            require(im.size == (480,320) and im.mode == "RGB", "Bad preview input")
            target = sampler.prep.processed(im)
            require(target.size == (832,480) and sampler.prep.verify_native(im, target) == 0., "Wrong transform")
            trace[row["file"]] = sampler.prep.rgb_sha(target)
    require(trace and not torch.cuda.is_initialized(), "Expected CPU-only preparation")
    save(PREP, dict(verified=True, checkpoint=MODEL, code=code(), dependencies=deps,
                    evidence=pins, cases=list(CASES), inputs=len(trace), input_sha256=q.digest(trace),
                    windows=[[0,120],[78,198]], max_tensor_error=0., vendor_lateral_offset_m=0.,
                    source_is_condition=True, output=[832,480], weights_loaded=False, diffusion_calls=0))
    print("VERIFIED CPU PREPROCESSING", len(trace), sha(PREP), flush=True)


def binding(root):
    native = read(root / "binding.json")
    case = native["case"]
    order(case)
    ready, prep = read(READY), read(PREP)
    require(ready["verified"] and ready["preprocessing"] == sha(PREP)
            and native["ready"] == sha(READY) and prep["verified"] and prep["checkpoint"] == MODEL
            and prep["code"] == code() and prep["evidence"] == evidence()
            and prep["cases"] == list(CASES) and prep["source_is_condition"] is True
            and prep["vendor_lateral_offset_m"] == 0., "Ready or preprocessing changed")
    done = read(root / "complete.json")
    digest = sha(root/"binding.json")
    require(done["verified"] and done["probe"] is native["probe"] is False
            and q.valid_sha(native["previous"]) and done["binding"] == digest
            and done["checkpoint"] == MODEL and done["case"] == case
            and done["images"] == 597 and done["training"] == 0, "Expected a full native run")
    plans = schedule.load()
    for cam in schedule.CAM:
        path = root / "native" / case / cam / "complete.json"
        receipt = read(path)
        require(done["receipts"][cam] == sha(path) and receipt["case"] == case and receipt["pins"] == digest
                and receipt["camera"] == cam and receipt["checkpoint"] == MODEL and receipt["probe"] is False
                and [x["raw"] for x in receipt["rows"]] == list(range(199))
                and all(x["gold_error"] == 0 and x["edit"] == schedule.edit(plans, case, x["raw"])
                        for x in receipt["rows"]), "Incomplete native capture")
        if cam == "front":
            for i, row in enumerate(receipt["rows"]):
                require(sha(path.parent / f"raw{i:03d}/native.png") == row["files"]["native.png"],
                        "Changed native front image")
    return dict(route=ROUTE, case=case, hardware=native["hardware"], container=str(native["container"]),
                binding=digest, capture=sha(root/"complete.json"), ready=sha(READY),
                front=done["receipts"]["front"], dependencies=prep["dependencies"], code=prep["code"])


def immutable(path, obj):
    if path.exists():
        require(read(path) == obj, f"Changed evidence at {path}. Preserve the old run")
    else:
        save(path, obj)


def work(root, case, start):
    return root / "recam" / case / "front/native" / str(start)


def location(folder, mode, repeat):
    require(mode in ("smoke", "restore", "entry", "formal") and
            (repeat == 0 or (repeat == 1 and mode in ("smoke","restore"))), "Unexpected job")
    return folder / (mode if repeat == 0 else mode+"_repeat")


def policy(mode):
    return {"entry":("smoke",1), "smoke":("smoke",12), "restore":("restore",12), "formal":("formal",50)}[mode]


def inspect(root, proof, pin, mode, start):
    """Check the isolated worker's identity and measured timing before using a receipt."""
    case = pin["case"]
    phase, steps = policy(mode)
    pair = work(root, case, start)/"inputs/pair.json"
    meta = read(pair)
    sampler.validate_protocol(meta)
    require(meta["raw_start"] == start and meta["root"] == str(root) and meta["case"] == case
            and meta["method"] == "native" and meta["camera"] == "front" and meta["lateral_offset_m"] == 0
            and meta["input_sha"] == meta["raw_capture_sha"] == pin["front"], "Wrong edited pair")
    ident = proof["identity"]
    require(proof["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE" and proof["phase"] == phase
            and proof["hardware"] == pin["hardware"] and proof["pair_path"] == str(pair)
            and ident["pair_sha256"] == sha(pair) and ident["case"] == case and ident["route"] == ROUTE
            and ident["camera"] == "front" and ident["method"] == "native" and ident["raw_start"] == start
            and ident["dependencies"] == pin["dependencies"] and ident["code"] == pin["code"]
            and ident["checkpoint_sha256"] == MODEL and ident["offset_m"] == ident["seed"] == 0
            and ident["steps"] == proof["finite_model_outputs"] == steps == len(proof["calls"])
            and proof["peak_reserved_bytes"] > 0 and proof["optimizer_updates"] == 0
            and proof["video"]["frames"] == len(proof["frames"]) == 121
            and [x["key"] for x in proof["frames"]] == [f"raw{i:03d}" for i in range(start,start+121)],
            "Wrong ReCam receipt")
    elapsed = [x["cuda_seconds"] for x in proof["calls"]]
    require(all(math.isfinite(x) and x > 0 for x in elapsed) and
            sum(elapsed) == proof["real_cuda_sampling_seconds"], "Invalid CUDA event duration")


def engineering(case, release, sample):
    """Also used to reconstruct and compare the gate from prior, immutable receipts."""
    pairs = []
    seconds = 0.
    for i, start in enumerate(order(case)*2):
        first, h = sample("smoke", start, i//2)
        replay, rh = sample("restore", start, i//2)
        require(replay["cold_restore_all_frame_hashes_equal"] is True
                and replay["cold_restore_receipt_sha256"] == h and replay["identity"] == first["identity"]
                and [x["rgb_sha256"] for x in first["frames"]] == [x["rgb_sha256"] for x in replay["frames"]],
                "Cold replay mismatch")
        elapsed = first["real_cuda_sampling_seconds"] + replay["real_cuda_sampling_seconds"]
        pairs.append(dict(start=start, repeat=i//2, original=h, restore=rh, cuda_s=elapsed))
        seconds += elapsed
        if seconds >= 600.:
            break
    require(600. <= seconds < math.inf, "Insufficient real CUDA time for formal sampling")
    other = order(case)[1]
    _, entry = sample("entry", other, 0)
    return dict(binding=release, case=case, cuda_seconds=seconds, pairs=pairs, other_window=entry,
                other_start=other, engineering_steps=len(pairs)*24+1, cold_replay_steps=len(pairs)*12)


def receipt(root, pin, mode, start, repeat):
    path = location(work(root, pin["case"], start), mode, repeat) / "complete.json"
    result = read(path)
    inspect(root, result, pin, mode, start)
    return result, sha(path)


def gate_check(root, pin, stage):
    release = sha(root / "recam_binding.json")
    case = pin["case"]
    require(read(root/"recam_review_smoke.json") == dict(previous=release, reviewed=True), "Native review")
    if stage == "smoke":
        return
    gate = engineering(case, release, lambda *args: receipt(root, pin, *args))
    require(gate == read(root / "gate.json"), "Smoke gate changed")
    if stage == "finish":
        require(read(root / "recam_review_first.json") == dict(previous=sha(root/"gate.json"), reviewed=True),
                "Missing smoke review")
        _, h = receipt(root, pin, "formal", order(case)[0], 0)
        require(read(root/"recam_first.json") == dict(gate=sha(root/"gate.json"), formal=h),
                "Changed first window")


def review(root, pin, phase, reviewed):
    require(reviewed and phase in PHASES, "Inspect previous outputs before using --reviewed")
    if phase != "smoke":
        gate_check(root, pin, phase)
    previous = {"smoke":"recam_binding.json", "first":"gate.json", "finish":"recam_first.json"}[phase]
    immutable(root / ("recam_review_"+phase+".json"), dict(previous=sha(root/previous), reviewed=True))


def runtime(root, pin):
    require(root.parent == HERE/"gpu_runs" and not (root/"recam").is_symlink(), "Expected a native run root")
    require(pin["container"] == Path("/proc/1/stat").read_text().split()[21]
            and pin["hardware"] == q.device(idle=True), "Hardware or boot changed")
    require(shutil.disk_usage(root).free > 10 << 30, "Low disk headroom")


def worker(root, mode, start, repeat, fd):
    """Dedicated process. Each replay reloads model and the saved pair of VAE tensors."""
    require(os.path.samestat(os.fstat(fd), parent.LEASE.stat()), "Missing inherited GPU lease")
    pin = binding(root)
    require(pin == read(root/"recam_binding.json"), "Changed worker inputs")
    runtime(root, pin)
    case = pin["case"]
    require(start in order(case), "Wrong window")
    stage = "smoke" if mode != "formal" else ("first" if start == order(case)[0] else "finish")
    gate_check(root, pin, stage)
    previous = {"smoke":"recam_binding.json", "first":"gate.json", "finish":"recam_first.json"}[stage]
    require(read(root / ("recam_review_"+stage+".json")) == dict(previous=sha(root/previous), reviewed=True),
            "Review does not cover the preceding stage")
    folder = work(root, case, start)
    out = location(folder, mode, repeat)
    phase, steps = policy(mode)
    prior = location(folder, "smoke", repeat) if mode == "restore" else None
    pair = sampler.prepare(root, case, "front", "native", start, folder/"inputs")
    proof = sampler.run(pair, out, phase, steps, prior)
    inspect(root, proof, pin, mode, start)


def execute(root, phase, pin, sample):
    case = pin["case"]
    first, second = order(case)
    gate = root / "gate.json"
    if phase == "smoke":
        immutable(gate, engineering(case, sha(root/"recam_binding.json"), sample))
    elif phase == "first":
        _, h = sample("formal", first, 0)
        immutable(root/"recam_first.json", dict(gate=sha(gate), formal=h))
    else:
        previous, h = receipt(root, pin, "formal", first, 0)
        current, h2 = sample("formal", second, 0)
        data = {first:previous, second:current}
        parent.join(root, case, [data[0],data[78]])
        path = root/"outputs"/case/"front.json"
        joined = read(path)
        require(len(joined["overlap_mae"]) == 43 and joined["first_of_second"] == 99
                and [x["raw"] for x in joined["rows"]] == list(range(199)), "Incomplete joined stream")
        immutable(root/"recam_complete.json", dict(verified=True, gate=sha(gate), joined=sha(path), case=case,
                  formal={str(first):h, str(second):h2}, formal_steps=100, front_frames=199,
                  training_updates=0, offline_only=True, human_verdict=None))


def run(root, phase, reviewed):
    require(phase in PHASES and reviewed, "Manual review required")
    with parent.LEASE.open("rb") as lease:
        q.lock(lease)
        pin = binding(root)
        runtime(root, pin)
        immutable(root/"recam_binding.json", pin)
        review(root, pin, phase, reviewed)
        status = root/"recam_status.json"

        def sample(mode, start, repeat):
            runtime(root, pin)
            log = root / f"recam_{mode}_{start}_{time.time_ns()}.log"
            fd = lease.fileno()
            cmd = [q.RECAM, "-Bu", HERE/"recam_stage.py", "_worker", root,
                   "--job", mode, str(start), str(repeat), str(fd)]
            with log.open("xb") as stream:
                proc = subprocess.Popen(cmd, cwd=HERE, env=q.env(q.RECAM), stdin=subprocess.DEVNULL,
                                        pass_fds=(fd,), stdout=stream, stderr=subprocess.STDOUT)
                save(status, dict(state="running", phase=phase, pid=proc.pid, mode=mode, start=start, log=str(log)))
                if proc.wait():
                    raise RuntimeError(log.read_text(errors="replace")[-1400:])
            require(pin == binding(root), "Inputs changed during sampling")
            return receipt(root, pin, mode, start, repeat)

        try:
            execute(root, phase, pin, sample)
        except BaseException as exc:
            save(status, dict(state="failed", phase=phase, reason=str(exc)[-1400:]))
            raise
        save(status, dict(state=phase+"_complete", case=pin["case"], gate=sha(root/"gate.json")))
        print("VERIFIED", phase, pin["case"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("audit", *PHASES, "_worker"))
    p.add_argument("root", nargs="?", type=Path)
    p.add_argument("--reviewed", action="store_true")
    p.add_argument("--job", nargs=4, help=argparse.SUPPRESS)
    args = p.parse_args()
    configure()
    if args.phase == "audit":
        audit()
    elif args.root is None:
        p.error("Provide the verified native run directory")
    elif args.phase == "_worker":
        action, start, repeat, fd = args.job
        worker(args.root.resolve(strict=True), action, int(start), int(repeat), int(fd))
    else:
        run(args.root.resolve(strict=True), args.phase, args.reviewed)
