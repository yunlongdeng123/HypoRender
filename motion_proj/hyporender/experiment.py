"""Paired counterfactual queries. Use scripts/run_hyporender_cpu.py on shared hosts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from .loop import ClosedLoop, observe
from .s1 import CAMERAS, CHECKPOINT, S1Renderer
from .state import Snapshot
from .traffic import StreetWorldBridge
from .vision import VisualFollower

START = 3  # command at step 3, first possible change in the step-4 observation


def write(path, data):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_bytes((encoded + "\n").encode())


def equal_prefix(a, b, last):
    if min(len(a), len(b)) <= last:
        raise ValueError("Incomplete shared prefix")
    for i in range(last + 1):
        for key in ("digest", "views", "decision", "metrics"):
            if a[i].get(key) != b[i].get(key):
                raise ValueError(f"Different {key} before intervention at step {i}")


def compare(base, case):
    pairs = list(zip(base, case))
    def first(f):
        return next((a["raw"] for a, b in pairs if f(a) != f(b)), None)
    def dist(f):
        return float(max(np.linalg.norm(np.subtract(f(a), f(b))) for a, b in pairs))
    def action(row):
        return row["decision"]["acceleration"]
    return dict(common_states=len(pairs),
                first_rgb_raw={k:first(lambda r: r["views"][k]["sha256"]["rgb"]) for k in CAMERAS},
                first_actor_raw={k:first(lambda r: r["actors"][k]["xyz"]) for k in ("a20","a9","a0")},
                first_ego_raw=first(lambda r:r["ego_xyz"]),
                first_ego_decision_raw=next((a["raw"] for a,b in pairs
                    if "decision" in a and "decision" in b and action(a) != action(b)), None),
                max_ego_delta_m=dist(lambda r:r["ego_xyz"]),
                max_actor_delta_m={k:dist(lambda r:r["actors"][k]["xyz"]) for k in ("a20","a9","a0")})


def run(args):
    import resource
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not __debug__:
        raise RuntimeError("CPU-only experiment with checks enabled")
    J = args.jobs
    metric = J/"scene065_edit_20261213/metric"
    official = J/"streetworld_recam_20261212/official"
    out = args.output
    world = StreetWorldBridge(J)
    policy = VisualFollower(args.weights)
    import torch
    if torch.cuda.is_initialized() or torch.get_num_threads() != 1:
        raise RuntimeError("Unexpected worker configuration")
    controls = {}
    def frame(branch, ob):
        i = ob.state.step
        if i == 0 and branch in ("baseline", "delete_a3"):
            for cam, view in ob.views.items():
                Image.fromarray(view["rgb"]).save(out/f"{branch}_{cam}.png")
        if i == 0 and branch == "baseline":
            # Shadow evaluation only. A missing camera is not a world edit.
            rgb = {k: v["rgb"].copy() for k, v in ob.views.items()}
            rgb["front"].fill(0)
            controls["black_front_no_step"] = policy.act(rgb, ob.state.speed_mps)
            folder = J/"S1_front3_vehicle_box_only_20261210/extension40/media/step_035000"
            source = json.loads((folder/"manifest.json").read_bytes())
            gold = folder/"raw070.png"
            if (source["sha256"] != CHECKPOINT or source["engineering"]
                    or sha256(gold.read_bytes()).hexdigest() != source["frames"][70]["sha256"]):
                raise ValueError("Original native reference changed")
            with Image.open(gold) as im:
                original = np.asarray(im.convert("RGB"))
            mae = {k:float(np.abs(ob.views[k]["rgb"].astype(int)-original[:, j*480:(j+1)*480]).mean())
                   for j,k in enumerate(CAMERAS)}
            if max(mae.values()) > .12:
                raise ValueError(f"Initial native RGB mismatch {mae}")
            controls["initial_rgb_mae"] = mae
        if i % 5 == 0:
            print(branch, i, "peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)

    with S1Renderer(metric, cache_cameras=True) as renderer:
        loop = ClosedLoop(world, renderer, policy)
        runs = {}
        def branch(key, schedule, steps=args.steps, **kw):
            rows = loop.rollout(key, steps, schedule, control_a20=True, on_frame=frame, **kw)
            write(out/(key+".json"), rows)
            runs[key] = rows
            return rows

        def coast(i):
            return {"pickup_accel": 0.}

        def brake(i):
            return coast(i) if i < START else dict(pickup_accel=0., lead_accel=-3.)

        base = branch("baseline", coast)
        braking = branch("brake_a9", brake)
        pickup = branch("start_a20", lambda i: {"pickup_accel": 0. if i < START else 2.})
        fixed = branch("replay_ego", brake, steps=min(args.steps, len(base)-1), replay=base)
        # Preserve a20's intervention but remove the a9 response. Steering is
        # computed by the same controller and the realized a9 path is checked.
        def fixed_lead(i):
            if i < START:
                return coast(i)
            return dict(pickup_accel=2., lead_accel=base[i+1]["metrics"]["actions"]["a9"]["a"])
        replay_a9 = branch("replay_a9", fixed_lead, steps=min(args.steps, len(base)-1))
        for case in (braking, pickup, fixed, replay_a9):
            equal_prefix(base, case, START)
        if any(a["actors"]["a9"]["xyz"] != b["actors"]["a9"]["xyz"] for a,b in zip(base,replay_a9)):
            raise ValueError("a9 replay diverged from the baseline")
        if any(a["ego_xyz"] != b["ego_xyz"] for a,b in zip(base, fixed)):
            raise ValueError("Fixed-action replay changed ego trajectory")
        deleted = branch("delete_a3", coast, steps=3, remove_a3=True)
        for row in deleted:
            if (row["actors"]["a3"]["active"] or any(v["pixels"]["a3"] for v in row["views"].values())
                    or "a3" in row["metrics"]["actions"]):
                raise ValueError("a3 survived deletion")
        if (base[0]["metrics"]["occupied_centres"] != deleted[0]["metrics"]["occupied_centres"] + 1
                or any(base[0]["views"][k]["pixels"]["a3"] <= 0 for k in ("front", "front_right"))):
            raise ValueError("Deletion control missing")
        # Reset after a deletion and rerun the real models. Then reverse all
        # actor keys for a moved snapshot without advancing the simulator.
        restored = branch("restore", coast, steps=2)
        equal_prefix(base, restored, 1)
        original = loop.current
        data = world.reference(original.raw)
        ref = Snapshot.capture(data, branch="log", step=original.step)
        reverse = {k:vars(a) for k,a in reversed(list(original.actors.items()))}
        permuted = Snapshot.capture(dict(data, actors=reverse, ego_pose=original.ego_pose,
                                         speed_mps=original.speed_mps), branch="order", step=original.step)
        if (original.digest != permuted.digest or original.digest != base[2]["digest"]
                or restored[2]["views"] != base[2]["views"]
                or observe(renderer, permuted, ref).audit() != base[2]["views"]):
            raise ValueError("Restore / ordering mismatch")

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized unexpectedly")
    sources = [p for p in Path(__file__).parent.glob("*.py")]
    external = [metric/"ego/cpu_replay.py", metric/"ego/checks/poses.json", metric/"cpu_backend.py",
                metric/"libsplat_metric.so", metric/"candidates.json", official/"bridge.py",
                official.parent/"loop/world.py", J/"hugsim_alignment_20261206/code/physics.py"]
    totals = {k:dict(states=len(v), decisions=len(v)-1, end_raw=v[-1]["raw"],
                     collision=v[-1]["metrics"]["collision"],
                     min_lead_gap_m=min(r["metrics"]["lead_gap_m"] for r in v),
                     on_lane=sum(r["metrics"]["on_lane"] for r in v),
                     drivable=sum(r["metrics"]["road"]["drivable"] for r in v))
              for k,v in runs.items()}
    summary = dict(scene="waymo-val-065", execution=str(out), version="hyporender.cpu.v1",
                   source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sources},
                   external_sha256={str(p.relative_to(J)):sha256(p.read_bytes()).hexdigest() for p in external},
                   streetworld=subprocess.check_output(["git","-C",str(official/"repo"),"rev-parse","HEAD"]).decode().strip(),
                   s1=CHECKPOINT, detector=policy.model_hash, torch=torch.__version__,
                   cuda_initialized=torch.cuda.is_initialized(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   training_updates=0, scene_step_s=0.1, command_raw=70+START, steps=args.steps,
                   prefix_verified_through_raw=70+START, restored_states=3, permutation_checks=1,
                   offline_recam=False, totals=totals,
                   controls=controls, pickup_response=compare(replay_a9, pickup),
                   compared_to_baseline={k:compare(base, runs[k]) for k in ("brake_a9","start_a20","replay_ego","replay_a9")},
                   feedback=compare(fixed, braking),
                   timing_s_p50_p95={k:np.percentile([r[k] for seq in runs.values() for r in seq if k in r],
                                                      [50,95]).tolist()
                                    for k in ("render_s","policy_s","simulation_s")},
                   records_sha256={p.name:sha256(p.read_bytes()).hexdigest()
                                   for p in out.iterdir() if p.suffix in (".json",".png")})
    write(out/"summary.json", summary)
    print("complete", totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("jobs","weights","output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--steps", type=int, required=True, choices=range(5,81))
    run(p.parse_args())
