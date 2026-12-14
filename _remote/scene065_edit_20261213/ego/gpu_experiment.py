"""Manual-only GPU entry. Audit is CPU-safe. No daemon, timer or power action.

python -Bu gpu_experiment.py audit
python -Bu gpu_experiment.py run <fresh-run-id> --group speed
python -Bu gpu_experiment.py run <fresh-run-id> --group following
"""
from pathlib import Path
import argparse
from contextlib import contextmanager
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gpu_queue as q
import gpu_inputs as source
from scene import read, save, sha, SHA

CHECKS = source.CHECKS
LEASE = HERE.parents[2] / "S1_front3_recam199_20261211/queue/gpu.lock"
GROUPS = dict(speed=("slow4","fast4"), following=("idm_base","idm_brake"))
WORKER = HERE / "appearance_stage.py"
SAMPLER = HERE.parent / "single/window.py"
ROUTE = "scene065_ego_longitudinal_v1"


def windows():
    return [list(range(start, start+121)) for start in (0,78)]


def validate():
    assert __debug__, "Do not disable verification"
    plans, _, fp = source.rig._bind(source.rig._read(CHECKS))
    a,b = windows()
    assert sorted(set(a+b)) == list(range(199)) and len(set(a)&set(b)) == 43
    assert tuple(k for pair in GROUPS.values() for k in pair) == source.CASES
    for pair in GROUPS.values():
        for case in pair:
            assert case in plans and plans[case].shape == (199,2,3)
            assert not plans[case][:11].any()
    assert np.allclose(plans["slow4"],-plans["fast4"],atol=1e-9)
    assert not plans["slow4"][108:].any() and not plans["fast4"][:,1].any()
    assert not plans["idm_base"][:,1].any() and plans["idm_brake"][:,1].any()
    assert np.array_equal(plans["idm_brake"][:15,0],plans["idm_base"][:15,0])
    assert not np.array_equal(plans["idm_brake"][15:,0],plans["idm_base"][15:,0])
    assert "residual_brake" not in plans
    return dict(route=ROUTE, native=source.pins(), fingerprint=fp, checkpoint=SHA,
                worker=sha(WORKER), sampler=sha(SAMPLER), controller=sha(__file__),
                driver=sha(HERE.parent / "gpu_queue.py"), bridge=sha(HERE.parent / "recam_bridge.py"))


def audit():
    pins = validate()
    ckpt, _, _ = source.rig.gpu.metadata()
    assert read(CHECKS/"poses.json")["cameras"] == pins["fingerprint"]
    assert sha(ckpt) == SHA
    for file in (q.S1,q.RECAM,LEASE):
        assert file.is_file(),file
    recam = read(CHECKS/"preprocessing.json")
    assert recam["verified"] and recam["inputs"] == 847 and recam["checkpoint"] == SHA
    assert recam["code"]["ego"] == pins["worker"] and recam["code"]["single"] == pins["sampler"]
    assert recam["code"]["captures"] == pins["native"]["gpu_inputs.py"]
    assert recam["code"]["parent"]["bridge"] == pins["bridge"]
    for n in ("profiles","causal","poses","cpu"):
        assert recam["evidence"][n] == sha(CHECKS/(n+".json"))
    for name in ("log_slow4_fast4","replay_brake_idm_base_idm_brake"):
        assert recam["evidence"][name] == sha(HERE/"sequence"/name/"complete.json")
    with LEASE.open("rb") as lease:
        q.lock(lease)
    space = shutil.disk_usage(HERE).free
    assert space > (10 << 30), "Insufficient disk headroom"
    save(CHECKS/"ready.json", dict(verified=True, binding=pins, minimum_free_bytes=10 << 30, queued=False,
         preprocessing=sha(CHECKS/"preprocessing.json"), groups=GROUPS, windows=[[0,120],[78,198]],
         minimum_smoke_cuda_s=600, smoke_pair_steps=[12,12], max_pairs=4, entry_steps=1, steps=50, seed=0,
         motion="native pose, edited source = condition, zero lateral parameter",
         first_stage="smoke", cameras=list(source.CAMS), recam_cameras=["front"],
         exposure_count=597, training=False, gpu_started=False))
    print("READY FOR MANUAL GPU START",flush=True)


def join(root, case, receipts):
    a, b = [p["frames"] for p in receipts]
    assert len(a)==len(b)==121
    def diff(x,y):
        with Image.open(x["path"]) as first, Image.open(y["path"]) as second:
            return float(abs(np.asarray(first,dtype=float)-np.asarray(second)).mean())
    # Use one common seam in the centre of the 43-frame overlap.
    # A fixed cut keeps identical raw ownership across the counterfactual pair.
    seam = 99
    frames = a[:seam] + b[seam-78:]
    assert [r["key"] for r in frames] == ["raw%03d"%i for i in range(199)]
    assert all(sha(r["path"]) == r["sha256"] for r in frames)
    data = dict(checkpoint=SHA, case=case, fps=10, camera="front", first_of_second=seam,
        overlap_mae=[diff(a[i],b[i-78]) for i in range(78,121)],
        cut_mae=diff(frames[seam-1],frames[seam]), before_mae=diff(frames[seam-2],frames[seam-1]),
        after_mae=diff(frames[seam],frames[seam+1]), gate=sha(root / "gate.json"),
        rows=[dict(raw=i,path=r["path"],sha256=r["sha256"]) for i,r in enumerate(frames)])
    save(root / "outputs" / case / "front.json",data)


def unchanged(root, selected):
    # ReCam attends across time. Only the raw renderer is a causal observation.
    indices = list(range(11))
    if selected == GROUPS["speed"]:
        indices += list(range(108,199))
    def rows(case, path):
        return read(root/path[0]/case/path[1])["rows"]
    for cam in source.CAMS:
        a,b = [rows(key, ("native",cam+"/complete.json")) for key in selected]
        assert all(a[i]["rgb"]==b[i]["rgb"] for i in indices)
    a,b = [rows(key, ("outputs","front.json")) for key in selected]
    mae = {}
    for i in indices:
        with Image.open(a[i]["path"]) as x, Image.open(b[i]["path"]) as y:
            mae[str(i)] = float(abs(np.asarray(x,dtype=float)-np.asarray(y)).mean())
    save(root/"unchanged.json", dict(raw_indices=indices, native_matches=3*len(indices),
                                  recam_front_mae=mae, offline_only=True))


@contextmanager
def running(root):
    try:
        yield
    except BaseException as exc:
        save(root/"status.json", dict(state="failed", error=type(exc).__name__, reason=str(exc)[-1500:]))
        raise


def run(name, group):
    assert re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name)
    release = read(CHECKS/"ready.json")
    assert release["verified"] and release["binding"] == validate()
    assert release["preprocessing"] == sha(CHECKS / "preprocessing.json")
    root = HERE / "gpu_runs" / name
    assert not root.is_symlink() and not root.parent.is_symlink()
    selected = GROUPS[group]
    with LEASE.open("rb") as lease:
        q.lock(lease)
        hardware = q.device(idle=True)
        assert shutil.disk_usage(HERE).free > (10 << 30)
        binding = dict(release["binding"], hardware=hardware, group=group,
                       ready=sha(CHECKS/"ready.json"), container=Path("/proc/1/stat").read_text().split()[21])
        if root.exists():
            assert read(root/"binding.json") == binding, "Use a fresh run ID for this release and boot"
        else:
            save(root/"binding.json", binding)

        def worker(python, script, args):
            assert q.device(idle=True) == hardware and validate() == release["binding"]
            logfile = root / ("worker_%d.log" % time.time_ns())
            cmd = [str(python),"-Bu",str(script),*map(str,args)]
            with logfile.open("xb") as log:
                p = subprocess.Popen(cmd, cwd=HERE, env=q.env(python), stdout=log, stderr=subprocess.STDOUT,
                                     pass_fds=(lease.fileno(),), stdin=subprocess.DEVNULL)
                save(root/"status.json", dict(state="running", pid=p.pid, command=cmd, log=str(logfile)))
                rc = p.wait()
            if rc:
                save(root/"status.json", dict(state="failed", code=rc, log=str(logfile)))
                raise RuntimeError(logfile.read_text(errors="replace")[-1600:])
            assert validate() == release["binding"]

        def sample(mode, case, start, steps):
            args = [mode,root,case,"front","native",start]
            if mode=="smoke":
                args.extend(["--steps",steps])
            worker(q.RECAM, WORKER, args)
            leaf = "entry" if mode=="smoke" and steps==1 else mode
            path = root / "recam" / case / "front/native" / str(start) / leaf / "complete.json"
            proof = read(path)
            ident = proof["identity"]
            assert proof["phase"] == mode and ident["route"] == ROUTE and proof["hardware"] == hardware
            assert ident["steps"] == len(proof["calls"]) == steps and ident["seed"] == ident["offset_m"] == 0
            assert ident["case"] == case and ident["raw_start"] == start and ident["checkpoint_sha256"] == SHA
            assert ident["dependencies"] == read(CHECKS/"preprocessing.json")["dependencies"]
            assert len(proof["frames"]) == 121 and proof["video"]["frames"]==121
            assert proof["peak_reserved_bytes"] > 0 and proof["optimizer_updates"] == 0
            assert proof["finite_model_outputs"] == steps and proof["real_cuda_sampling_seconds"] > 0
            return proof, sha(path)

        with running(root):
            execute(root, selected, worker, sample)


def execute(root, selected, worker, sample):
    binding = read(root / "binding.json")
    # The first front pair supplies real 121-frame inputs for the short run.
    # All three physical cameras are captured once and verified on resume.
    worker(q.S1, HERE/"gpu_inputs.py", [root,*selected])
    for case in selected:
        for cam in source.CAMS:
            out = read(root / "native" / case / cam / "complete.json")
            assert out["pins"] == binding["native"] and out["checkpoint"] == SHA
            assert [r["raw"] for r in out["rows"]] == list(range(199)) and all(r["gold_error"] == 0 for r in out["rows"])
    pairs = []
    seconds = 0.
    for case, start in [(selected[0],0), (selected[1],78), (selected[0],78), (selected[1],0)]:
        a, first = sample("smoke",case,start,12)
        b, replay = sample("restore",case,start,12)
        assert b["cold_restore_all_frame_hashes_equal"] and b["cold_restore_receipt_sha256"] == first
        assert [f["rgb_sha256"] for f in a["frames"]] == [f["rgb_sha256"] for f in b["frames"]]
        elapsed = a["real_cuda_sampling_seconds"] + b["real_cuda_sampling_seconds"]
        pairs.append(dict(case=case, start=start, first=first, cold_replay=replay, cuda_s=elapsed))
        seconds += elapsed
        if seconds >= 600:
            break
    assert seconds >= 600, "Engineering budget below 600 s, no formal run"
    _, entry = sample("smoke",selected[1],78,1)
    save(root/"gate.json",dict(binding=sha(root/"binding.json"), cuda_seconds=seconds, pairs=pairs,
                              other_window=entry, engineering_steps=24*len(pairs)+1))
    for case in selected:
        join(root, case, [sample("formal",case,i,50)[0] for i in (0,78)])
    unchanged(root, selected)
    save(root/"status.json",dict(state="complete",cases=selected,native_frames=1194,recam_frames=398,
                                 gate=sha(root/"gate.json"),training=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit","run","check"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--group", choices=list(GROUPS),default="speed")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    if args.action=="audit":
        audit()
    elif args.action=="run":
        if not args.name:
            parser.error("Provide run ID")
        run(args.name,args.group)
    else:
        print(validate())
