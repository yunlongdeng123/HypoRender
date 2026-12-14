"""Scene-065 offline inference controller. No implicit launch or power actions.

    python -Bu gpu_queue.py self-test
    python -Bu gpu_queue.py run <run_id>       # foreground, also resumes this ID
    python -Bu gpu_queue.py status <run_id>
    python -Bu gpu_queue.py verify <run_id>    # inspect a complete run without CUDA

Each stage runs in a fresh process. Incomplete attempts remain on disk. A resumed
run must use exactly the same release, runtime inputs, GPU and boot as its start.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "gpu_runs"
S1 = Path("/root/autodl-tmp/envs/drivingeditor/bin/python")
RECAM = Path("/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/env/bin/python")
SHA = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CAMS = ("front", "front_left", "front_right")
CASES = ("E4", "E5")
ROUTE = "scene065_dynamic_35k"
SMOKE_SECONDS = 600
SMOKE_STEPS = 12
SCRIPTS = ("gpu_queue.py", "preflight.py", "gpu_sequence.py", "gpu_backend.py",
           "recam_bridge.py", "renderer.py", "scene.py", "capture.py", "appearance.py",
           "ground.py", "road_patch.py", "registry.json", "candidates.json", "inputs.json", "plan.json",
           "release.json")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def frozen():
    return {n: sha(ROOT / n) for n in SCRIPTS}


def device(idle=False):
    def query(kind, fields):
        return subprocess.check_output(["nvidia-smi", "--query-" + kind + "=" + fields,
                "--format=csv,noheader"], text=True, timeout=15).strip()

    gpu = query("gpu", "name,uuid,memory.total")
    check(len(gpu.splitlines()) == 1 and "GPU-" in gpu, "Expected one visible GPU with UUID")
    if idle:
        active = query("compute-apps", "pid")
        check(not active, "GPU already has compute jobs: " + active)
    return dict(boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                hostname=socket.gethostname(), gpu=gpu)


def env(python):
    e = os.environ.copy()
    for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "SCENE065_JOBS"):
        e.pop(k, None)
    e.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", GIT_OPTIONAL_LOCKS="0",
             OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    if python == S1:
        e["CUDA_HOME"] = "/usr/local/cuda-11.8"
        e["PATH"] = e["CUDA_HOME"] + "/bin:" + e["PATH"]
        e["LD_LIBRARY_PATH"] = e["CUDA_HOME"] + "/lib64:" + e.get("LD_LIBRARY_PATH", "")
    e["PATH"] = str(python.parent) + ":" + e["PATH"]
    return e


def preflight():
    check(all(p.is_file() for p in (S1, RECAM)), "Missing inference environment")
    subprocess.run([S1, "-Bu", ROOT / "preflight.py", "--verify"], cwd=ROOT, env=env(S1),
                   check=True, stdin=subprocess.DEVNULL)


def lock(file):
    import fcntl
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Another scene-065 queue or surviving worker holds the lock") from exc


def bind(expected, actual):
    check(expected == actual, "Different runtime, boot, GPU, input or code. Use a new run ID")


def run_dir(name):
    check(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", name), "Unsafe run ID")
    p = RUNS / name
    check(not RUNS.is_symlink() and not p.is_symlink(), "Use a dedicated output directory")
    return p


@dataclass(frozen=True)
class Stage:
    name: str
    action: str
    source: str = ""
    case: str = ""
    camera: str = ""
    steps: int = 0
    prior: str = ""

    @property
    def renderer(self):
        return self.action in ("probe", "engineering", "formal_s1")

    @property
    def receipt(self):
        return "pair.json" if self.action == "prepare" else "complete.json"

    def argv(self, out, outputs):
        if self.renderer:
            mode = "formal" if self.action == "formal_s1" else self.action
            return [S1, "-Bu", ROOT / "gpu_sequence.py", mode, out]
        cmd = [RECAM, "-Bu", ROOT / "recam_bridge.py", self.action]
        src = outputs[self.source]
        if self.action == "prepare":
            return cmd + [src, out, "--case", self.case, "--camera", self.camera]
        cmd += [src / "pair.json", out]
        if self.action == "smoke":
            return cmd + ["--steps", str(self.steps)]
        if self.action == "restore":
            return cmd + ["--from", outputs[self.prior]]
        check(self.action == "formal" and self.steps == 50, "Invalid formal invocation")
        return cmd


def steps(case):
    return [f"{case}_{i:03d}" for i in range(121)]


def sequence_info(meta, action, plan):
    mode = "formal" if action == "formal_s1" else action
    keys = meta["keys"]
    cameras = ("front",) if mode == "engineering" else CAMS
    check(meta["mode"] == mode and meta["checkpoint"] == SHA and valid_sha(meta["digest"])
          and meta["states"] == len(keys) == len(set(keys))
          and sorted(meta["cameras"]) == sorted(cameras), "Incorrect S1 sequence receipt")
    if mode == "probe":
        check(keys[0] == "base" and keys[-1] == "base_restore" and "a9_3" in keys
              and meta["layer_count"] > 0 and valid_sha(meta["layer_sha256"])
              and 0 <= meta["max_closure_error"] < 1e-5, "Missing or invalid S1 layer test")
    elif mode == "engineering":
        check(keys == steps("E4"), "Engineering must render E4 front for 121 simulation steps")
    else:
        check(len(keys) == 256 and set(keys) == set(plan) - {"a9_5"}
              and set(steps("E4") + steps("E5")) <= set(keys), "Formal coverage or stress exclusion")
    return cameras


def sequence(out, meta, action, plan):
    cameras = sequence_info(meta, action, plan)
    check(meta["anchor_raw"] == 70 and meta["plan_sha256"] == sha(ROOT / "plan.json")
          and meta["frames"] == len(meta["keys"]) * len(cameras) and meta["optimizer_updates"] == 0,
          "S1 plan or frame count changed")
    manifest, candidates, signatures, layers = {}, {}, {}, {}
    for k in meta["keys"]:
        check(k in plan or k == "base_restore", "Unknown state")
        p = out / k
        manifest[k] = sha(p / "receipt.json")
        row = read(p / "receipt.json")
        check(row["checkpoint"] == SHA and row["key"] == k
              and row["anchor_raw"] == 70 and row["plan_sha256"] == meta["plan_sha256"]
              and set(row["views"]) == set(cameras) and manifest[k] == meta["receipts"][k]
              and abs(row["timestamp"] - plan.get(k, 0)) < 1e-8, "Wrong state receipt: " + k)
        signatures[k] = digest(row["views"])
        for cam in cameras:
            for suffix in ("native.png", "candidate.png", "control.png", "geometry.npz"):
                check(cam + "_" + suffix in row["files"], "Missing S1 output")
            if action == "probe":
                check(cam + "_layers.npz" in row["files"], "Missing layer dump")
                layers[k + "/" + cam] = row["views"][cam]["layers"]["hashes"]
        for n, expected in row["files"].items():
            f = (p / n).resolve(strict=True)
            check(p in f.parents and sha(f) == expected, "Invalid state file: " + n)
        candidates[k] = {cam: row["files"][cam + "_candidate.png"] for cam in cameras}
    check(meta["digest"] == digest(signatures) and manifest == meta["receipts"], "S1 digest mismatch")
    result = dict(states=len(manifest), frames=len(manifest)*len(cameras),
                  manifest_sha256=digest(manifest), digest=meta["digest"])
    if action == "probe":
        check(meta["restored"] is True and meta["cpu_comparisons"] == meta["frames"]
              and meta["a20_uncovered_pixels"] > 0 and meta["layer_sha256"] == digest(layers)
              and meta["layer_count"] == 4 * len(layers), "Incomplete layer probe")
        result.update(layer_sha256=meta["layer_sha256"], layer_count=meta["layer_count"],
                      max_closure_error=meta["max_closure_error"])
    else:
        result["e4_front"] = digest([candidates[k]["front"] for k in steps("E4")])
    return result


def pairing(out, pair, job, src):
    check(pair["route"] == ROUTE and pair["case"] == job.case and pair["camera"] == job.camera
          and pair["input_folder"] == str(src) and pair["checkpoint_sha256"] == SHA
          and pair["anchor_raw"] == 70 and pair["fps"] == 10 and pair["frame_count"] == 121
          and pair["verified_native_preprocessing"] == len(pair["rows"]) == 121
          and pair["source_condition_pose_equal"] is True and pair["lateral_offset_m"] == 0,
          "Wrong prepared input")
    for i, row in enumerate(pair["rows"]):
        k = f"{job.case}_{i:03d}"
        src_file = src / k / (job.camera + "_candidate.png")
        frame = out / "frames" / (k + ".png")
        check(row["step"] == i and row["key"] == k and row["timestamp_s"] == i / 10
              and row["camera"] == job.camera and row["input_path"] == str(src_file)
              and row["receipt_sha256"] == sha(src / k / "receipt.json")
              and row["input_sha256"] == sha(src_file) and row["source"] == row["condition"]
              and row["source"]["path"] == str(frame) and row["source"]["sha256"] == sha(frame),
              "Prepared pair differs at " + k)
    return dict(frames=121, case=job.case, camera=job.camera)


def sampler(meta, job, hardware, pair, prior):
    ident = meta["identity"]
    check(meta["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE" and meta["phase"] == job.action
          and meta["hardware"] == hardware and ident["route"] == ROUTE and ident["seed"] == 0
          and ident["camera"] == job.camera and ident["case"] == job.case
          and ident["steps"] == meta["finite_model_outputs"] == len(meta["calls"]) == job.steps
          and ident["pair_sha256"] == sha(pair) and meta["pair_path"] == str(pair)
          and ident["checkpoint_sha256"] == SHA and ident["anchor_raw"] == 70
          and meta["peak_reserved_bytes"] > 0 and meta["optimizer_updates"] == 0
          and [r["key"] for r in meta["frames"]] == steps(job.case), "Invalid ReCam receipt")
    times = [r["cuda_seconds"] for r in meta["calls"]]
    check(all(math.isfinite(t) and t > 0 for t in times)
          and meta["real_cuda_sampling_seconds"] == sum(times), "Invalid CUDA time")
    if prior is not None:
        check(meta["cold_restore_from"] == str(prior)
              and meta["cold_restore_receipt_sha256"] == sha(prior / "complete.json")
              and meta["cold_restore_all_frame_hashes_equal"] is True
              and ident == read(prior / "complete.json")["identity"], "Cold replay failed")
    else:
        check(meta["cold_restore_from"] is None, "Unexpected restored run")
    return dict(frames=121, cuda_seconds=sum(times), steps=job.steps,
                peak_reserved_bytes=meta["peak_reserved_bytes"], deps=digest(ident["dependencies"]))


def workflow(submit, seal):
    """All production stages are downstream of the persisted smoke certificate."""
    a = submit(Stage("probe", "probe"))
    b = submit(Stage("probe_replay", "probe"))
    check(a["digest"] == b["digest"] and a["layer_sha256"] == b["layer_sha256"],
          "S1 cold probe or layers changed")
    eng = submit(Stage("engineering", "engineering"))
    submit(Stage("eng_pair", "prepare", "engineering", "E4", "front"))
    total = 0.0
    pairs = 0
    deps = None
    while total < SMOKE_SECONDS:
        pairs += 1
        name = f"smoke_{pairs:03d}"
        for action, label, prior in (("smoke", name, ""), ("restore", name + "_restore", name)):
            result = submit(Stage(label, action, "eng_pair", "E4", "front", SMOKE_STEPS, prior))
            deps = deps or result["deps"]
            t = result["cuda_seconds"]
            check(result["deps"] == deps and math.isfinite(t) and t > 0, "Invalid smoke runtime")
            total += t
    entry = submit(Stage("next_entry", "smoke", "eng_pair", "E4", "front", 1))
    check(entry["deps"] == deps, "Next sampler entry changed")
    gate = dict(smoke_pairs=pairs, paired_cuda_seconds=total, next_entry_cuda_seconds=entry["cuda_seconds"],
                engineering_steps=pairs * 2 * SMOKE_STEPS + 1, recam_dependencies=deps,
                s1_cold_replay=True, s1_layers_sha256=a["layer_sha256"])
    seal(gate)
    full = submit(Stage("s1_formal", "formal_s1"))
    check(eng["e4_front"] == full["e4_front"], "Formal E4 differs from engineering inputs")
    windows, seconds = {}, 0.
    for case in CASES:
        for camera in CAMS:
            key = case + "_" + camera
            submit(Stage(key + "_pair", "prepare", "s1_formal", case, camera))
            row = submit(Stage(key, "formal", key + "_pair", case, camera, 50))
            check(row["deps"] == deps, "Formal ReCam dependency drift")
            windows[key] = row["frames"]
            seconds += row["cuda_seconds"]
    check(len(windows) == 6 and set(windows.values()) == {121}, "Incomplete production output")
    return dict(engineering=gate, s1_states=full["states"], s1_frames=full["frames"],
                formal_windows=windows, recam_frames=sum(windows.values()), formal_steps=300,
                formal_cuda_seconds=seconds, checkpoint=SHA, optimizer_updates=0)


class Queue:
    def __init__(self, folder, lease, verify):
        self.folder, self.lease, self.verify = folder, lease, verify
        self.outputs, self.finished = {}, {}
        self.stage = "preflight"
        self.gate = None

    def status(self, state, **fields):
        if self.verify:
            return
        save(self.folder / "state.json", dict(status=state, current_stage=self.stage, updated=time.time(),
             pid=os.getpid(), stages_complete=list(self.finished), gate_sha256=self.gate, **fields))

    def launch(self, argv, attempt, out):
        log = attempt / "worker.log"
        t0 = time.monotonic()
        with log.open("xb") as f:
            # An orphaned worker continues to hold the lock even if SSH or the
            # queue exits before it writes the committed stage receipt.
            with subprocess.Popen(argv, cwd=ROOT, env=env(argv[0]), stdin=subprocess.DEVNULL,
                                  stdout=f, stderr=subprocess.STDOUT, pass_fds=(self.lease.fileno(),)) as p:
                while True:
                    progress = out / "progress.json"
                    details = read(progress) if progress.is_file() else dict(
                        state_receipts=len(list(out.glob("*/receipt.json"))),
                        prepared_frames=len(list((out / "frames").glob("*.png"))))
                    self.status("RUNNING", job_pid=p.pid, log=str(log), output=str(out),
                                elapsed_seconds=time.monotonic()-t0, progress=details)
                    try:
                        rc = p.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        continue
        save(attempt / "exit.json", dict(code=rc, wall_seconds=time.monotonic()-t0))
        check(rc == 0, f"Worker failed with code {rc}. Log {log}")

    def unchanged(self):
        bind(self.binding["frozen"], frozen())
        if not self.verify:
            bind(self.binding["hardware"], device())
        if self.gate is not None:
            check(sha(self.folder / "smoke_gate.json") == self.gate, "Smoke gate changed")

    def seal(self, data):
        self.stage = "smoke_gate"
        self.status("CHECKING_SMOKE")
        check(data["paired_cuda_seconds"] >= SMOKE_SECONDS and data["s1_cold_replay"]
              and data["next_entry_cuda_seconds"] > 0, "Smoke requirements not met")
        self.unchanged()
        path = self.folder / "smoke_gate.json"
        record = dict(binding_sha256=self.signature, requirements=data, stages=dict(self.finished))
        if path.exists() or self.verify:
            bind(read(path), record)
        else:
            preflight()
            save(path, record)
        self.gate = sha(path)

    def assess(self, job, out):
        data = read(out / job.receipt)
        if job.renderer:
            return sequence(out, data, job.action, self.plan)
        source = self.outputs[job.source]
        if job.action == "prepare":
            return pairing(out, data, job, source)
        stats = sampler(data, job, self.binding["hardware"], source / "pair.json", self.outputs.get(job.prior))
        subprocess.run([RECAM, "-Bu", ROOT / "recam_bridge.py", "verify", out],
                       cwd=ROOT, env=env(RECAM), check=True, stdin=subprocess.DEVNULL)
        return stats

    def submit(self, job):
        self.stage = job.name
        self.status("VALIDATING_STAGE")
        self.unchanged()
        if job.action in ("formal_s1", "formal") or job.source == "s1_formal":
            check(self.gate, "Formal job without a smoke gate")
        spec = dict(binding_sha256=self.signature, stage=vars(job), gate_sha256=self.gate,
                    upstream_sha256=digest(self.finished))
        stage = self.folder / "stages" / job.name
        committed = stage / "accepted.json"
        # Only the current attempt can be recovered. Never fall back to an
        # earlier successful launch with a different input or command.
        previous = committed.is_file()
        if self.verify:
            check(previous, "Missing committed stage: " + job.name)
        ticket = stage / "active.json"
        attempt = None
        if ticket.exists():
            index = read(ticket)
            bind(index["spec"], spec)
            check(re.fullmatch("[0-9]+", index["attempt"]), "Invalid attempt ID")
            candidate = stage / index["attempt"]
            valid_exit = not (candidate / "exit.json").exists() or read(candidate / "exit.json")["code"] == 0
            if (candidate / "out" / job.receipt).is_file() and valid_exit:
                attempt = candidate
        if not attempt:
            check(not previous and not self.verify, "Missing completed stage: " + job.name)
            attempt = stage / str(time.time_ns())
            attempt.mkdir(parents=True)
            command = job.argv(attempt / "out", self.outputs)
            index = dict(spec=spec, attempt=attempt.name, argv=list(map(str, command)))
            save(attempt / "request.json", index)
            save(ticket, index)
            if job.action != "prepare":
                bind(self.binding["hardware"], device(idle=True))
            self.launch(command, attempt, attempt / "out")
        out = attempt / "out"
        bind(index, read(attempt / "request.json"))
        bind(index["argv"], list(map(str, job.argv(out, self.outputs))))
        proof = out / job.receipt
        data = dict(request_sha256=sha(ticket), receipt_sha256=sha(proof), output=str(out))
        if previous:
            check(read(committed)["receipt_sha256"] == data["receipt_sha256"], "Committed output changed")
        self.status("CHECKING_RESULT", output=str(out))
        self.unchanged()
        data["metrics"] = self.assess(job, out)
        if previous:
            bind(data, read(committed))
        else:
            save(committed, data)
        self.finished[job.name] = sha(committed)
        self.outputs[job.name] = out
        print("VERIFIED", job.name, str(out), flush=True)
        return data["metrics"]

    def execute(self):
        path = self.folder / "binding.json"
        fin = self.folder / "complete.json"
        if fin.is_file():
            self.verify = True
        files = frozen()
        hardware = read(path)["hardware"] if self.verify else device(idle=True)
        self.binding = dict(frozen=files, hardware=hardware, checkpoint=SHA, route=ROUTE,
                            folder=str(self.folder), recipe=dict(min_seconds=SMOKE_SECONDS,
                            smoke_steps=SMOKE_STEPS, formal_steps=50, seed=0))
        if path.exists() or self.verify:
            bind(self.binding, read(path))
        else:
            check(not self.folder.exists() or not any(self.folder.iterdir()), "Unbound nonempty run folder")
            save(path, self.binding)
        self.signature = sha(path)
        self.status("PREFLIGHT")
        try:
            preflight()
            records = read(ROOT / "plan.json")["records"]
            self.plan = {r["key"]: r["request"]["timestamp"] for r in records}
            check(len(self.plan) == len(records) == 257 and "a9_5" in self.plan, "Unexpected scene plan")
            summary = workflow(self.submit, self.seal)
            self.stage = "acceptance"
            self.status("FINAL_AUDIT")
            self.unchanged()
            bind(self.signature, sha(path))
            for name, expected in self.finished.items():
                accepted = self.folder / "stages" / name / "accepted.json"
                bind(expected, sha(accepted))
                receipt = "pair.json" if name.endswith("_pair") else "complete.json"
                bind(read(accepted)["receipt_sha256"], sha(self.outputs[name] / receipt))
            result = dict(status="SCENE065_GPU_COMPLETE", summary=summary, smoke_gate_sha256=self.gate,
                          binding_sha256=self.signature, stages=self.finished,
                          outputs={n: str(out) for n, out in self.outputs.items()})
            if self.verify:
                bind(result, read(fin))
            else:
                save(fin, result)
                self.status("COMPLETE", receipt_sha256=sha(fin))
            print(json.dumps(dict(complete=str(fin), sha256=sha(fin), **summary)))
        except BaseException as exc:
            self.status("FAILED", reason=f"{type(exc).__name__}: {exc}")
            raise


def self_test():
    """Exercise the actual schedule, command assembly and failure gates entirely in memory."""
    def simulate(seconds, fault=""):
        jobs, outputs, certificates = [], {}, []

        def submit(j):
            out = ROOT / "simulation_only" / j.name
            command = list(map(str, j.argv(out, outputs)))
            check(j.name not in outputs and str(out) in command and "-Bu" in command, "Assembly error")
            outputs[j.name] = out
            jobs.append(j.name)
            if j.action in ("formal_s1", "formal"):
                check(certificates, "Formal test reached without gate")
            if j.renderer:
                check(command[0] == str(S1) and "gpu_sequence.py" in command[2], "S1 interpreter")
                return dict(digest="1" if fault == "probe" and j.name == "probe_replay" else "0",
                            layer_sha256="1" if fault == "layers" and j.name == "probe_replay" else "0",
                            e4_front="1" if fault == "candidate" and j.action == "formal_s1" else "0",
                            states=256, frames=768)
            check(command[0] == str(RECAM) and "recam_bridge.py" in command[2], "ReCam interpreter")
            if j.action == "prepare":
                check(command[-4:] == ["--case", j.case, "--camera", j.camera], "Pair arguments")
                return {}
            check(command[4] == str(outputs[j.source] / "pair.json"), "Pair wiring")
            if j.action == "restore":
                check(command[-2:] == ["--from", str(outputs[j.prior])], "Cold replay wiring")
            if j.action == "smoke":
                check(command[-2:] == ["--steps", str(j.steps)], "Smoke wiring")
            if j.action == "formal":
                check(len(command) == 6 and j.steps == 50, "Formal budget")
            return dict(cuda_seconds=seconds, deps="bad" if j.name == fault else "frozen",
                        frames=120 if fault == "short" else 121)

        def certify(data):
            check(not certificates and jobs[-1] == "next_entry"
                  and data["paired_cuda_seconds"] >= 600, "Premature smoke gate")
            certificates.append(data)

        result = workflow(submit, certify)
        check(result["recam_frames"] == 726 and result["s1_frames"] == 768, "Formal counts")
        return jobs, certificates[0]

    one, gate1 = simulate(300.)
    two, gate2 = simulate(250.)
    check(gate1["smoke_pairs"] == 1 and gate2["smoke_pairs"] == 2
          and len(two) == len(one)+2, "Smoke minimum or repeat failed")
    failures = 0

    def reject(fn, *args):
        nonlocal failures
        try:
            fn(*args)
        except ValueError:
            failures += 1
        else:
            raise AssertionError("Bad test accepted: " + str(args)[:120])

    for fault in ("probe", "layers", "smoke_001_restore", "next_entry", "candidate", "E5_front", "short"):
        reject(simulate, 300., fault)
    for t in (0., -1., math.nan, math.inf):
        reject(simulate, t)
    for name in ("../old", ".", "/abs", "foo/bar", "bad name"):
        reject(run_dir, name)
    original = dict(boot_id="A", gpu="A", frozen="A")
    for field in original:
        reject(bind, original, dict(original, **{field:"B"}))
    plan = steps("E4") + steps("E5") + ["base", "a9_5"] + [f"static_{i}" for i in range(13)]
    keys = [k for k in plan if k != "a9_5"]
    formal = dict(mode="formal", keys=keys, states=256, cameras=list(CAMS), checkpoint=SHA, digest=SHA)
    sequence_info(formal, "formal_s1", plan)
    for change in (dict(checkpoint="0"*64), dict(cameras=["front"]), dict(keys=keys[1:] + ["a9_5"])):
        reject(sequence_info, dict(formal, **change), "formal_s1", plan)
    return dict(status="IN_MEMORY_TEST_PASSED", one_pair_stage_count=len(one),
                repeat_stage_count=len(two), rejected=failures, gpu_calls=0, files_written=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("self-test")
    for cmd in ("run", "verify", "status"):
        cmds.add_parser(cmd).add_argument("run_id")
    args = parser.parse_args()
    if args.command == "self-test":
        print(json.dumps(self_test()))
        return
    folder = run_dir(args.run_id)
    if args.command == "status":
        print(json.dumps(read(folder / "state.json"), indent=2))
    elif args.command == "verify":
        Queue(folder, None, True).execute()
    else:
        RUNS.mkdir(exist_ok=True)
        # The original S1 and ReCam queue use this same inode. Never truncate it.
        with (ROOT.parents[1] / "S1_front3_recam199_20261211/queue/gpu.lock").open("rb") as lease:
            lock(lease)
            Queue(folder, lease, False).execute()


if __name__ == "__main__":
    main()
