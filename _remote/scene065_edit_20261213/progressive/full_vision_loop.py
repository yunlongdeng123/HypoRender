"""R11. Run under drivingeditor with CUDA_VISIBLE_DEVICES empty.

New directory next to full_state02. The independent detector process accepts
only raw RGB bytes. Delayed queues, actuator, world and evaluator stay here.
Use --branch brake (a9_slow) or base (original a9) for matched controls.
"""
from collections import deque
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
STATE = HERE.parent/"full_state02"
VIS = HERE.parents[3]/"streetworld_recam_20261212/official/venv/bin/python"
sys.path.insert(0, str(STATE))
from full_state_observation import Observation, Plans, cpu, f, CAM
from full_state import sha, digest, read, require
from full_vision_rgb import Follow, MODEL_SHA

TAKEOVER = 10
STAGES = (4, 17, 199)


class Drive:
    """Actuator integrates target speed along the logged lane tangent only."""
    def __init__(self, s):
        self.s = s
        self.x = self.a = 0.
        self.v = None

    def arrive(self, i):
        if i == 0:
            return
        dt = (self.s.stamps[i]-self.s.stamps[i-1])*1e-6
        prev, curr = [np.asarray(self.s.base[j]["ego"]) for j in (i-1, i)]
        u = prev[:2, 0]/np.linalg.norm(prev[:2, 0])
        travel = float((curr[:2, 3]-prev[:2, 3])@u)
        if i <= TAKEOVER:
            self.v = max(0., travel/dt)
        else:
            vn = max(0., self.v+self.a*dt)
            duration = dt if self.v+self.a*dt >= 0 else -self.v/self.a
            self.x += .5*(self.v+vn)*duration-travel
            self.v = vn

    def setpoint(self, i, target):
        if i < TAKEOVER or i == 198:
            return None
        dt = (self.s.stamps[i]-self.s.stamps[i-1])*1e-6
        desired = min(2.5, max(-4.5, 1.8*(target-self.v)))
        self.a += min(3*dt, max(-3*dt, desired-self.a))
        return self.a


def world(p, branch, i, x):
    req = p.request("a9_slow" if branch == "brake" else "log", i)
    if x:
        req["actors"]["ego"] = f.controlled(f.shifted(p.s.base[i]["ego"], forward=x))
    return p.s.compile(req)


def camera(io, tx):
    batch = io.render(tx)
    views, rgbs, calibration, layers = batch["views"], [], {}, {}
    assert list(views) == list(CAM) and views["front"]["K"][0][0] == 520.4241797641531
    for k in CAM:
        v = views[k]
        rgbs.append(v["rgb"].tobytes())
        calibration[k] = {key:v[key] for key in ("K","T_map_camera","timestamp_s","exposure_offset_ms")}
        layers[k] = v["digests"]
    owner = views["front"]["owner"]
    y, x = np.where(owner == f.NAMES["a9"])
    box = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)] if len(x) else None
    return b"".join(rgbs), dict(raw=batch["raw"], world=tx.sha256, timestamp_us=batch["timestamp_us"],
              rgb=[layers[k]["rgb"] for k in CAM], calibration=calibration,
              layer_sha256=digest(layers), audit_only_a9_front_bbox=box)


class Client:
    def __init__(self, delay):
        self.delay = delay
        self.child = subprocess.Popen([str(VIS), "-Bu", str(HERE/"full_vision_rgb.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=HERE)
        self.meta = json.loads(self.child.stdout.readline())
        assert self.meta["script"] == sha(HERE/"full_vision_rgb.py") and self.meta["weights"] == MODEL_SHA
        self.waiting = deque()
        self.checker = Follow()

    def push(self, i, data, signatures):
        self.waiting.append((i, data, signatures))
        if i < self.delay:
            return None
        j, pixels, sigs = self.waiting.popleft()
        assert j == i-self.delay and len(pixels) == 3*480*320*3
        self.child.stdin.write(pixels)
        self.child.stdin.flush()
        reply = json.loads(self.child.stdout.readline())
        assert reply["rgb"] == sigs and self.checker.act(reply["detections"]) == reply["policy"]
        return dict(input_raw=j, **reply)

    def close(self):
        self.child.stdin.close()
        assert self.child.wait(timeout=30) == 0


def run(branch):
    cpu.cpu()
    start = time.monotonic()
    root = HERE/branch
    root.mkdir(exist_ok=False)
    p = Plans()
    clients = {}
    paths = {d:[] for d in (0, 3, 6)}
    drives = {d:Drive(p.s) for d in paths}
    with Observation(p.s) as io:
        try:
            for d in paths:
                clients[d] = Client(d)
            cpu.put(root/"binding.json", dict(branch=branch, binding=io.binding, scene=p.s.identity,
                cpu_affinity=sorted(os.sched_getaffinity(0)), source=sha(__file__),
                policy=clients[0].meta, cams=list(CAM), checkpoint=f.MODEL, clock_us=p.s.stamps,
                observation_sha256=sha(STATE/"full_state_observation.py"),
                cases_sha256=sha(STATE/"full_state_cases.py"), takeover=TAKEOVER))
            actual = 0
            for i in range(199):
                identical = {}
                for d in paths:
                    drive = drives[d]
                    drive.arrive(i)
                    commit = world(p, branch, i, drive.x)
                    if commit.sha256 not in identical:
                        identical[commit.sha256] = camera(io, commit)
                        actual += 1
                    data, obs = identical[commit.sha256]
                    assert obs["raw"] == i and obs["world"] == commit.sha256
                    feedback = clients[d].push(i, data, obs["rgb"])
                    assert (feedback is None) == (i < d)
                    cmd = drive.setpoint(i, feedback["policy"]["target_mps"] if feedback else None)
                    row = dict(raw=i, delay=d, observation=obs, received=feedback, command_mps2=cmd,
                               speed_mps=drive.v, shift_m=drive.x)
                    paths[d].append(digest(row))
                    cpu.put(root/str(d)/f"raw{i:03}.json", row)
                    if d == 0 and (i < 4 or i % 10 == 0):
                        pol = feedback["policy"]
                        print(branch, i, round(time.monotonic()-start, 2), pol["reason"],
                              pol["monocular_gap_m"], drive.x, drive.v, flush=True)
                if i+1 in STAGES:
                    n = i+1
                    checks = {}
                    for d, hashes in paths.items():
                        rows = [read(root/str(d)/f"raw{j:03}.json") for j in range(n)]
                        assert hashes == [digest(row) for row in rows]
                        assert all(row["received"] is None if j < d else
                                   row["received"]["input_raw"] == j-d and
                                   row["received"]["rgb"] == rows[j-d]["observation"]["rgb"]
                                   for j, row in enumerate(rows))
                        assert all((r["command_mps2"] is not None) == (TAKEOVER <= j < 198)
                                   for j, r in enumerate(rows))
                        checks[str(d)] = dict(trace=digest(hashes),
                            received=max(0, n-d), detected=sum(r["received"] is not None and
                            r["received"]["policy"]["reason"] == "follow" for r in rows))
                    receipt = dict(steps=n, branches=checks, actual_triples=actual,
                                   binding=sha(root/"binding.json"), elapsed=time.monotonic()-start)
                    cpu.put(root/f"stage{n:03}.json", receipt)
                    print(receipt, flush=True)
        finally:
            for client in clients.values():
                client.close()


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--branch", choices=("brake", "base"), required=True)
    run(arg.parse_args().branch)
