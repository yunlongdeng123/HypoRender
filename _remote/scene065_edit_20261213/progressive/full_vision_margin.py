"""R11. One fixed 3.50 m stopping allowance and the tested missed-frame limiter.

Run from the remote full_vision01 workspace under the CPU drivingeditor
interpreter. Keep all old trial folders and receipts read-only.
    python -Bu full_vision_margin.py pilot
    python -Bu full_vision_margin.py rest
"""
from collections import deque
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import full_vision_rgb as rgb
from full_vision_guard import Nearest, TimeBuffer
from full_vision_fallback import Monotone, PINS

HERE = Path(__file__).resolve().parent
OUT = HERE/"margin35"
FIXED = 3.50
SEALED = dict(PINS, tri_full_vision_fallback="594bb1ecd39189801643e6c111e1bc4404ab7eda5e51d906e858a9dbc876c0dc")
SEALED["tri_full_vision_fallback.json"] = SEALED.pop("tri_full_vision_fallback")
ARMS = [("brake",0), ("brake",3), ("brake",6), ("base",0), ("base",3), ("base",6)]


class Setpoint(Nearest):
    def act(self, detections):
        # Same association, side buffer and speed law as TimeBuffer. Only
        # the stopping allowance changes, including during re-acquisition.
        row = super().act(detections)
        gap = row["monocular_gap_m"]
        room = max(0., gap-FIXED-(.40 if row["nearby_side_views"] else 0.)) if gap is not None else 0.
        a, tau = 1.25, 1.
        row["target_mps"] = min(10., .62*room, math.sqrt(2*a*room+(a*tau)**2)-a*tau)
        return row


class Policy(Monotone):
    def __init__(self):
        super().__init__()
        self.policy = Setpoint()


def connect(delay):
    import full_vision_loop as loop
    client = loop.Client.__new__(loop.Client)
    client.delay = delay
    client.waiting = deque()
    client.checker = Policy()
    client.child = subprocess.Popen([str(loop.VIS), "-Bu", str(Path(__file__).resolve()), "detector"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=OUT)
    client.meta = json.loads(client.child.stdout.readline())
    assert client.meta["weights"] == rgb.MODEL_SHA and client.meta["script"] == loop.sha(HERE/"full_vision_rgb.py")
    return client


def verify_inputs():
    from full_vision_loop import cpu, sha, read
    cpu.cpu()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and len(os.sched_getaffinity(0)) <= 2
    assert all(sha(HERE/p)==h for p,h in SEALED.items())
    old = read(HERE/"tri_full_vision_guard.json")
    bindings = old["streams"]["base_d0"]["receipts"]["binding"]["code"]
    assert all(sha(HERE/f)==v for f,v in bindings.items())
    assert sha(HERE/"full_vision_fallback.py")==read(HERE/"tri_full_vision_fallback.json")["source"]
    return old


def branch(p, io, active, delay, old):
    import full_vision_assess as audit
    from full_vision_loop import Drive, camera, world, read, sha, digest, cpu, STAGES
    name = f"{active}_d{delay}"
    reference = old["streams"][name]
    folder = OUT/name
    folder.mkdir(exist_ok=False)
    start = time.monotonic()
    client = connect(delay)
    drive = Drive(p.s)
    rows = []
    try:
        binding = dict(branch=active, delay=delay, camera=io.binding, policy=client.meta, scene=p.s.identity,
                       fixed_stop_m=FIXED, signed=SEALED, includes_fallback=True,
                       code={f:sha(HERE/f) for f in ("full_vision_margin.py","full_vision_loop.py",
                              "full_vision_rgb.py","full_vision_fallback.py","full_vision_guard.py",
                              "full_vision_assess.py")})
        assert io.binding==reference["receipts"]["binding"]["binding"]
        assert client.meta==reference["receipts"]["binding"]["detector"]
        cpu.put(folder/"binding.json",binding)
        for i in range(199):
            drive.arrive(i)
            tx = world(p,active,i,drive.x)
            data,obs = camera(io,tx)
            assert obs["raw"]==i and obs["world"]==tx.sha256
            if i<=10:
                assert digest(obs["rgb"])==reference["series"]["triple_rgb_sha256"][i]
            reply = client.push(i,data,obs["rgb"])
            cmd = drive.setpoint(i,reply["policy"]["target_mps"] if reply else None)
            item = dict(raw=i, delay=delay, observation=obs, received=reply,
                        command_mps2=cmd, speed_mps=drive.v, shift_m=drive.x)
            cpu.put(folder/f"raw{i:03}.json",item)
            rows.append(item)
            if i+1 in STAGES:
                disk = [read(folder/f"raw{j:03}.json") for j in range(i+1)]
                assert disk==rows
                stage = dict(n=i+1, binding=digest(binding), trace=digest(rows),
                             rendered_triples=i+1, delivered=max(0,i+1-delay))
                cpu.put(folder/f"stage{i+1:03}.json",stage)
            if (i+1) in STAGES or i%20==0:
                print(name,i,round(time.monotonic()-start,1),drive.v,drive.x,flush=True)
        audit.Follow = Policy
        result, _ = audit.replicate(p,active,delay,199,rows)
        result.update(elapsed_s=time.monotonic()-start, binding=digest(binding), delay=delay, branch=active)
        cpu.put(folder/"audit.json",result)
        print(name,"audited",result["geometry"],flush=True)
        return result
    finally:
        client.close()


def main(which):
    from full_vision_loop import Plans, Observation, cpu, sha, read
    assert which in ("pilot","rest")
    old = verify_inputs()
    if which=="pilot":
        OUT.mkdir(exist_ok=False)
        arms=ARMS[:1]
    else:
        gate=read(OUT/"pilot.json")
        assert gate["passed"] and gate["source"]==sha(__file__)
        assert gate["audit"]==sha(OUT/"brake_d0/audit.json")
        arms=ARMS[1:]
    p = Plans()
    with Observation(p.s) as io:
        for active,delay in arms:
            result = branch(p,io,active,delay,old)
            if which=="pilot":
                geom=result["geometry"]
                passed = geom["gap_screen_2m"] and all(x["no_contact_certified"] for x in geom["actor_checks"])
                gate=dict(passed=passed, audit=sha(OUT/"brake_d0/audit.json"), source=sha(__file__),
                          fixed_stop_m=FIXED, geometry=geom, signed=SEALED)
                cpu.put(OUT/"pilot.json",gate)
    verify_inputs()


if __name__=="__main__":
    if sys.argv[1:]==["detector"]:
        rgb.Follow = Policy
        rgb.server()
    else:
        main(sys.argv[1])
