"""Run the two 35K inference routes on one AutoDL GPU and preserve each attempt across SSH sessions."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone


ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "queue"
ATTEMPTS = QUEUE / "attempts"
SELECTED = ROOT.parent / "S1_front3_vehicle_box_only_20261210/extension40/selected.json"
CHECKPOINT = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
BOOT = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
SGT = timezone(timedelta(hours=8))
DEPENDENCIES = {
    "qwen_layers": (),
    "recam_smoke": (),
    "qwen_smoke": ("qwen_layers",),
    "qwen_layers_full": ("qwen_layers",),
    "recam_keep_front": ("recam_smoke",),
    "recam_keep_left": ("recam_smoke",),
    "recam_keep_right": ("recam_smoke",),
    "qwen_all": ("qwen_layers", "qwen_smoke"),
    "recam_edit_front": ("recam_smoke", "qwen_all"),
}
REQUIRED = set(DEPENDENCIES) - {"qwen_layers_full"}


def now():
    return datetime.now(SGT).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def inside(value):
    candidate = (ROOT / value).resolve()
    if ROOT not in candidate.parents:
        raise ValueError(f"Receipt or task path falls outside this run: {value}")
    return candidate


def signature(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def specs():
    result = {}
    for owner in ("qwen", "recam"):
        path = ROOT / owner / "job_specs.json"
        if not path.is_file():
            continue
        for job, spec in read(path).items():
            assert job in DEPENDENCIES and job.startswith(owner + "_"), job
            assert isinstance(spec["argv"], list) and spec["argv"] and all(isinstance(v,str) for v in spec["argv"])
            inside(spec["receipt"])
            result[job] = spec
    return result


def receipt(spec):
    path = inside(spec["receipt"])
    payload = path.read_bytes()
    result = json.loads(payload)
    assert isinstance(result, dict) and result
    if "checkpoint_sha256" in result:
        assert result["checkpoint_sha256"] == CHECKPOINT
    return {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(payload).hexdigest()}


def gpu():
    info = subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,utilization.gpu,memory.used,memory.total",
                                    "--format=csv,noheader,nounits"], text=True, timeout=12).strip()
    name, uuid, util, used, total = [v.strip() for v in info.splitlines()[0].split(",")]
    pids = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],
                                   text=True, timeout=12).split()
    return dict(name=name, uuid=uuid, utilization_percent=int(util), used_mib=int(used),
                total_mib=int(total), compute_pids=[int(pid) for pid in pids if pid.isdigit()])


def held_lock(path):
    stream = path.open("a")
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return stream


def process_alive(pid, marker):
    cmd = Path("/proc") / str(pid) / "cmdline"
    try:
        return str(marker).encode() in cmd.read_bytes()
    except OSError:
        return False


def worker(attempt):
    launch = read(attempt / "request.json")
    spec = launch["spec"]
    result = dict(job=launch["job"], boot_id=BOOT, started_at_sgt=now())
    try:
        with held_lock(QUEUE / "gpu.lock") as gpu_lock:
            # The actual worker inherits the lock if its parent exits unexpectedly.
            env = {**os.environ, "PYTHONUNBUFFERED":"1", **spec.get("env", {})}
            proc = subprocess.Popen(spec["argv"], cwd=inside(spec.get("cwd", launch["job"].split("_")[0])),
                                    stdin=subprocess.DEVNULL, env=env, pass_fds=(gpu_lock.fileno(),))
            write(attempt / "worker.json", dict(pid=os.getpid(), child_pid=proc.pid, boot_id=BOOT, at_sgt=now()))
            rc = proc.wait()
            result["child_exit_code"] = rc
            if rc:
                raise RuntimeError(f"Task exited with code {rc}")
            result["receipt"] = receipt(spec)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result.update(finished_at_sgt=now(), finished_unix=time.time(), ok="error" not in result)
    write(attempt / "finish.json", result)
    return 0 if result["ok"] else 1


def launch(job, spec):
    parent = ATTEMPTS / job
    parent.mkdir(parents=True, exist_ok=True)
    attempt = parent / f"{time.time_ns()}"
    attempt.mkdir()
    write(attempt / "request.json", dict(job=job, spec=spec, signature=signature(spec), boot_id=BOOT,
                                         queued_at_sgt=now(), queued_unix=time.time()))
    with (attempt / "run.log").open("ab", buffering=0) as log:
        proc = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(attempt)],
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    write(attempt / "identity.json", dict(pid=proc.pid, boot_id=BOOT))


def status(job, spec):
    if spec is None:
        return {"status": "preparing_entry"}
    key=signature(spec)
    attempts=sorted((ATTEMPTS / job).glob("*/request.json"), reverse=True)
    failures=0
    last=None
    for path in attempts:
        attempt=path.parent
        req=read(path)
        rel=str(attempt.relative_to(ROOT))
        if (attempt/"finish.json").is_file():
            end=read(attempt/"finish.json")
            if req["signature"]!=key:
                continue
            if end["ok"]:
                try:
                    if receipt(spec)==end["receipt"]:
                        return dict(status="complete", attempt=rel, receipt=end["receipt"], at_sgt=end["finished_at_sgt"])
                except (OSError,AssertionError,ValueError):
                    pass
            failures+=1
            if last is None:
                last=dict(attempt=rel,error=end.get("error","Completion receipt changed"),finished_unix=end["finished_unix"])
        else:
            identity=read(attempt/"identity.json") if (attempt/"identity.json").is_file() else {}
            live=identity.get("boot_id")==BOOT and process_alive(identity.get("pid",0),attempt)
            child=read(attempt/"worker.json") if (attempt/"worker.json").is_file() else {}
            if live or time.time()-req["queued_unix"]<20:
                return dict(status="running",attempt=rel,worker_pid=identity.get("pid"),child_pid=child.get("child_pid"),
                            since=req["queued_at_sgt"])
            write(attempt/"finish.json",dict(ok=False,error="Worker interrupted before writing receipt",
                  finished_at_sgt=now(),finished_unix=time.time()))
            return dict(status="recovering",attempt=rel)
    if last:
        delay=time.time()-last["finished_unix"]
        if failures>=2 or delay<45:
            return dict(status="needs_repair" if failures>=2 else "retry_delay", failures=failures, **last)
    return dict(status="queued", prior_attempts=len(attempts))


def supervise():
    selected=read(SELECTED)
    assert selected["step"]==35000 and selected["sha256"]==CHECKPOINT and Path(selected["checkpoint"]).is_file()
    with held_lock(QUEUE/"supervisor.lock"):
        while True:
            registry=specs()
            jobs={k:status(k,registry.get(k)) for k in DEPENDENCIES if k in REQUIRED or k in registry}
            active=next((k for k,v in jobs.items() if v["status"]=="running"),None)
            hw=gpu()
            complete={k for k,v in jobs.items() if v["status"]=="complete"}
            ready=[]
            for k,v in jobs.items():
                if v["status"]!="queued":
                    continue
                deps=set(DEPENDENCIES[k]) | set(registry[k].get("requires",[]))
                if k=="qwen_all" and "qwen_layers_full" in registry:
                    deps.add("qwen_layers_full")
                missing=sorted(deps-complete)
                if missing:
                    v.update(status="waiting_dependency", waiting=missing)
                elif not all(inside(f).is_file() for f in registry[k].get("ready_files",[])):
                    v["status"]="waiting_input"
                else:
                    ready.append(k)
            finished=REQUIRED.issubset(complete)
            phase=("gpu_routes_complete" if finished else "running" if active else
                   "waiting_for_available_gpu" if ready and hw["compute_pids"] else
                   "ready_to_dispatch" if ready else "preparing_or_checking_dependencies")
            write(ROOT/"state.json",dict(phase=phase, supervisor_pid=os.getpid(),active=active,jobs=jobs,
                  updated_at_sgt=now(),host=socket.gethostname(),boot_id=BOOT,gpu=hw,power_policy="KEEP_ON",
                  selected_checkpoint_sha256=CHECKPOINT,selected_step=35000))
            if finished:
                return
            if active is None and ready and not hw["compute_pids"]:
                launch(ready[0],registry[ready[0]])
                time.sleep(1)
            else:
                time.sleep(8)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker",type=Path)
    args=cli.parse_args()
    if args.worker:
        sys.exit(worker(inside(args.worker)))
    supervise()
