"""Read-only ReCam inputs, isolated microbenchmark of step 1 on the 50-step schedule.

Use the ReCam environment with -B. --check verifies real inputs on CPU. --run
requires an idle, exclusively leased GPU. No frames are published, no model
code is changed and no result authorizes switching the production sampler.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
BASE = Path("/root/autodl-tmp/_wsjob")
RC = BASE / "NovelView_video_priors_20261209"
VENDOR = RC / "vendor/ReCamDriving/src/recamdriving"
LEASE = BASE / "S1_front3_recam199_20261211/queue/gpu.lock"
STREAM = HERE / "gpu_runs/creep05_full01/tri/front_left/stream.json"
STREAM_SHA = "18151247126574d0769d8544d9e603d4bb1e424750de08e155af571cb7866399"
PINS = {
    "pipeline.py": "a567933f05326127ea180ec01c43111e967b0abbe135979f9177e0f5a6e45d9f",
    "scheduler.py": "3f750cad91a736b9170179fbb7ac63fa024e51d2603ebbe7eb8392f7a0f0fc5c",
    "camera.py": "de43e4562230a19fee869698788964ffa338f2aa5c6132932344ec34b2a6d526",
    "loading.py": "3830d17b43d32cb73d25df78732b5a0ba2d39a8b5e3986aac0f9e846c69eaed0",
    "models/recamdriving_dit.py": "0032feadc908066a7e5b8ac28edda0bb42053e6bb19d3bb1959c841ba8c89992",
    "models/attention.py": "ad3c6ab7c9279137fe61e9a748bcdf4fc1449bb09e5917711314f00269e6233b",
}
SHAPE = (1, 16, 31, 60, 104)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path, expected):
    content = Path(path).read_bytes()
    require(hashlib.sha256(content).hexdigest() == expected, "Changed evidence " + str(path))
    return json.loads(content)


def inputs(weights=False):
    import torch
    torch.set_num_threads(4)
    stream = read(STREAM, STREAM_SHA)
    dep = stream["dependencies"]
    for name, expected in PINS.items():
        require(sha(VENDOR / name) == expected, "Vendor changed " + name)
    if weights:
        for key in ("model", "vae"):
            require(sha(dep[key]) == dep[key + "_sha256"], "Changed " + key)
    rows, meta = [], []
    require(stream["verified"] and [w["start"] for w in stream["windows"]] == [0, 78], "Windows")
    for w in stream["windows"]:
        p = read(w["receipt"], w["receipt_sha256"])
        ident = p["identity"]
        pair = read(w["pair"], w["pair_sha256"])
        z = p["encoded_latents"]
        checkpoint = read(p["checkpoint"]["path"], p["checkpoint"]["sha256"])
        require(p["phase"] == "formal" and ident["steps"] == len(p["calls"]) == 50
                and ident["raw_start"] == w["start"] and ident["offset_m"] == ident["seed"] == 0
                and ident["pair_sha256"] == w["pair_sha256"] and ident["dependencies"] == dep
                and ident["checkpoint_sha256"] == stream["checkpoint"] and checkpoint["identity"] == ident
                and [r["raw"] for r in pair["rows"]] == list(range(w["start"], w["start"] + 121))
                and all(r["source"] == r["condition"] for r in pair["rows"])
                and sha(z["path"]) == z["sha256"] == checkpoint["encoded_latents_sha256"],
                "Unbound latent pair")
        saved = torch.load(z["path"], map_location="cpu", weights_only=True)
        require(saved["pair_sha256"] == w["pair_sha256"], "Latent identity")
        a, b = saved["source"], saved["condition"]
        for x in (a, b):
            require(tuple(x.shape) == SHAPE and x.dtype == torch.bfloat16 and torch.isfinite(x).all(),
                    "Invalid saved VAE latent")
        rows.append((a, b))
        meta.append(dict(start=w["start"], encoded_sha256=z["sha256"], pair_sha256=w["pair_sha256"],
                         source_condition_bit_equal=torch.equal(a.view(torch.int16), b.view(torch.int16)),
                         historical_s_per_step=w["cuda_s"] / 50))
    require(not torch.equal(rows[0][0], rows[1][0]), "Expected different real windows")
    return stream, rows, meta


def compare(a, b):
    import torch
    require(a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16, "Incomparable outputs")
    require(torch.isfinite(a).all() and torch.isfinite(b).all(), "Nonfinite output")
    x, y = (t.contiguous().view(torch.int16) for t in (a, b))
    count = int((x != y).sum())
    err = (a.float() - b.float()).abs()
    return dict(bit_equal=count == 0, unequal_elements=count, elements=x.numel(),
                max_abs=err.max().item(), mean_abs=err.mean().item(),
                b1_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                b2_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest())


def initial_noise():
    import torch
    # Each production window restarts its own CPU generator at seed zero.
    return torch.randn(SHAPE, generator=torch.Generator("cpu").manual_seed(0), dtype=torch.float32)


def forward(pipe, samples, schedule):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from recamdriving.camera import build_lateral_camera_condition

    def stack(tensors):
        return (tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)).to("cuda", pipe.dtype)

    source, condition = (stack(list(group)) for group in zip(*samples))
    target = stack([initial_noise() for _ in samples])
    camera = stack([build_lateral_camera_condition(0., dtype=pipe.dtype).unsqueeze(0) for _ in samples])
    step = schedule.timesteps[0]
    # One shared timestep, exactly the official [1] embedding. Broadcast its
    # modulation over the two independent batch members, never over tokens.
    t = step.unsqueeze(0).to("cuda", pipe.dtype)
    x = torch.cat((target, source), dim=2)
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter()
    start.record()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        velocity = pipe.model(x, t, camera, condition)
    stop.record()
    stop.synchronize()
    seconds = time.perf_counter() - clock
    require(velocity.shape == target.shape and torch.isfinite(velocity).all(), "DiT output")
    updated = schedule.step(velocity, step, target)
    require(torch.isfinite(updated).all(), "Nonfinite update")
    stats = dict(batch=len(samples), cuda_s=start.elapsed_time(stop) / 1000., wall_s=seconds,
                 peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    return stats, dict(velocity=velocity.contiguous().cpu(), updated=updated.contiguous().cpu())


def worker(batch, folder, fd):
    import fcntl
    require(os.path.samestat(os.fstat(fd), LEASE.stat()), "Invalid GPU lease")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import torch
    stream, rows, _ = inputs()
    sys.path.insert(0, str(VENDOR.parent))
    from recamdriving.pipeline import ReCamDrivingPipeline
    from recamdriving.scheduler import FlowMatchScheduler
    result = dict(batch=batch, calls=[], torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
    started = time.perf_counter()
    try:
        dep = stream["dependencies"]
        require(torch.cuda.device_count() == 1, "Expected one GPU")
        result["total_bytes"] = torch.cuda.get_device_properties(0).total_memory
        pipe = ReCamDrivingPipeline.from_pretrained(dep["model"], vae_path=dep["vae"], device="cuda")
        require(pipe.dtype == torch.bfloat16, "Unexpected dtype")
        schedule = FlowMatchScheduler(num_inference_steps=50, shift=5.)
        torch.cuda.synchronize()
        result["load_s"] = time.perf_counter() - started
        result["timestep"] = float(schedule.timesteps[0])
        with torch.inference_mode():
            for idx in range(0, 2, batch):
                stats, values = forward(pipe, rows[idx:idx+batch], schedule)
                result["calls"].append(stats)
                if batch == 1:
                    torch.save(values, folder / f"reference{idx}.pt")
                else:
                    result["windows"] = []
                    for j in range(2):
                        ref = torch.load(folder / f"reference{j}.pt", map_location="cpu", weights_only=True)
                        result["windows"].append({k: compare(ref[k], v[j:j+1]) for k, v in values.items()})
        result.update(status="ok", cuda_s=sum(x["cuda_s"] for x in result["calls"]),
                      peak_allocated=max(x["peak_allocated"] for x in result["calls"]),
                      peak_reserved=max(x["peak_reserved"] for x in result["calls"]))
    except torch.cuda.OutOfMemoryError as error:
        result.update(status="oom", error=str(error)[:1200], peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved())
    result["worker_s"] = time.perf_counter() - started
    (folder / f"b{batch}.json").write_text(json.dumps(result, allow_nan=False))


def run(stream, meta, out):
    import fcntl
    require(out.parent.is_dir() and not out.exists(), "Choose a fresh output in an existing folder")
    report = dict(benchmark="ReCam first DiT step only", seed=0, schedule_steps=50, measured_steps=1,
                  stream_sha256=STREAM_SHA, script_sha256=sha(__file__), inputs=meta, official=PINS,
                  dependencies=stream["dependencies"], warmup_steps=0, training_updates=0,
                  full_replay_verified=False, variants={})
    with LEASE.open("rb") as lease, tempfile.TemporaryDirectory(prefix="batch_probe_") as tmp:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = Path(tmp)
        for batch in (1, 2):
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total",
                                           "--format=csv,noheader"], text=True).strip()
            active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                              "--format=csv,noheader"], text=True).strip()
            require(not active and gpu == stream["hardware"]["gpu"], "GPU occupied or changed")
            report["gpu"] = gpu
            cmd = [sys.executable, "-Bu", str(Path(__file__).resolve()), "--worker", str(batch),
                   "--folder", tmp, "--fd", str(lease.fileno())]
            try:
                proc = subprocess.run(cmd, pass_fds=(lease.fileno(),), timeout=200, capture_output=True, text=True)
                if proc.returncode:
                    info = dict(status="worker_failed", code=proc.returncode, error=proc.stderr[-1800:])
                else:
                    info = json.loads((folder / f"b{batch}.json").read_text())
            except subprocess.TimeoutExpired:
                info = dict(status="timeout")
            report["variants"][f"b{batch}"] = info
            print(f"B={batch}", info["status"], info.get("cuda_s"), file=sys.stderr, flush=True)
            report["status"] = info["status"]
            if info["status"] != "ok":
                break
    if report["status"] == "ok":
        a, b = (report["variants"][k] for k in ("b1", "b2"))
        report.update(speedup=a["cuda_s"] / b["cuda_s"], b2_seconds_per_window=b["cuda_s"] / 2,
                      bit_equal=all(r["bit_equal"] for w in b["windows"] for r in w.values()),
                      extra_reserved_bytes=b["peak_reserved"] - a["peak_reserved"])
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="CPU input and weight checks only")
    mode.add_argument("--run", action="store_true", help="Run both isolated GPU probes")
    mode.add_argument("--worker", type=int, choices=[1, 2], help=argparse.SUPPRESS)
    p.add_argument("--out", type=Path)
    p.add_argument("--fd", type=int, help=argparse.SUPPRESS)
    p.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker, args.folder, args.fd)
    if args.run and not args.out:
        p.error("--run requires --out logs/<fresh-name>.json")
    stream, _, meta = inputs(weights=True)
    if args.check:
        print(json.dumps(dict(stream_sha256=STREAM_SHA, inputs=meta, gpu_calls=0)))
        return
    report = run(stream, meta, args.out)
    print(json.dumps(report, allow_nan=False))
    return 0 if report["status"] in ("ok", "oom") else 1


if __name__ == "__main__":
    sys.exit(main())
