"""Launch one CPU-only HypoRender evaluation with bounded memory on shared Linux."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CGROUP = Path("/sys/fs/cgroup")
GIB = 1024 ** 3
RSS_LIMIT = 6 * GIB
ADDRESS_LIMIT = 12 * GIB
RESERVE = 16 * GIB


def memory():
    maximum = (CGROUP / "memory.max").read_text().strip()
    if not maximum.isdecimal():
        raise RuntimeError("Need a bounded cgroup to verify shared memory headroom")
    events = dict(line.split() for line in (CGROUP / "memory.events").read_text().splitlines())
    return dict(limit=int(maximum), current=int((CGROUP / "memory.current").read_text()),
                oom=int(events["oom"]), oom_kill=int(events["oom_kill"]))


def limits():
    os.nice(12)
    # No child processes are used for rendering or detection. This limit also
    # covers memory maps and library address space, independently of polling.
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = ADDRESS_LIMIT if hard == resource.RLIM_INFINITY else min(ADDRESS_LIMIT, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def launch(args):
    before = memory()
    if before["limit"] - before["current"] < RESERVE + ADDRESS_LIMIT:
        raise RuntimeError("Insufficient shared RAM for a bounded CPU run")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
               SCENE065_JOBS=str(args.jobs.resolve()))
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-Bu", "-m", "motion_proj.hyporender.experiment",
           "--jobs", str(args.jobs.resolve()), "--weights", str(args.weights.resolve()),
           "--output", str(root), "--steps", str(args.steps)]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, preexec_fn=limits)
    status = Path(f"/proc/{proc.pid}/status")
    peak = 0
    floor = before["limit"] - before["current"]
    try:
        while proc.poll() is None:
            now = memory()
            floor = min(floor, now["limit"] - now["current"])
            try:
                rows = status.read_text().splitlines()
            except ProcessLookupError:
                break
            except FileNotFoundError:
                break
            peak = max([peak] + [int(r.split()[1])*1024 for r in rows if r.startswith("VmHWM:")])
            if (peak >= RSS_LIMIT or floor < RESERVE or now["oom"] != before["oom"]
                    or now["oom_kill"] != before["oom_kill"]):
                raise RuntimeError("Shared memory guard stopped the CPU worker")
            time.sleep(.25)
        if proc.wait() != 0:
            raise RuntimeError(f"HypoRender worker exited with {proc.returncode}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        stats = dict(boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                     before=before, after=memory(), min_headroom_bytes=floor,
                     sampled_peak_rss_bytes=peak, max_rss_bytes=RSS_LIMIT, reserve_bytes=RESERVE,
                     max_address_bytes=ADDRESS_LIMIT, exit_code=proc.returncode)
        (root / "resources.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=Path, default=Path("/root/autodl-tmp/_wsjob"))
    p.add_argument("--weights", type=Path, default=Path.home()/".cache/torch/hub/checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth")
    p.add_argument("--steps", type=int, choices=range(5, 81), default=16, metavar="5..80")
    p.add_argument("--output", type=Path, required=True)
    launch(p.parse_args())
