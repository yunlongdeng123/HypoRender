"""Additional R11 CPU diagnostic. Separate from the frozen three-delay experiment.

The two corrections address different risks. Nearest changes the image
association only. TimeBuffer also reserves stopping distance for one second.
Each invocation is a fresh closed loop and writes a separate immutable trace.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

import full_vision_guard as g
import full_vision_rgb as rgb

HERE = Path(__file__).resolve().parent
RULES = {"nearest":g.Nearest, "buffer":g.TimeBuffer}


def run(rule, delay, condition):
    import full_vision_loop as loop
    import full_vision_assess as audit
    from full_vision_loop import Observation, Plans, cpu, digest, sha, read, Drive, CAM
    cpu.cpu()
    start = time.monotonic()
    folder = HERE/f"trial_{rule}_{condition}_{delay}"
    folder.mkdir(exist_ok=False)
    scene = Plans()
    vehicle = Drive(scene.s)
    client = loop.Client.__new__(loop.Client)
    client.delay = delay
    client.waiting = loop.deque()
    client.checker = RULES[rule]()
    client.child = subprocess.Popen([str(loop.VIS), "-Bu", str(Path(__file__).resolve()), rule, "detector"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=HERE)
    rows = []
    try:
        meta = json.loads(client.child.stdout.readline())
        assert meta["weights"] == rgb.MODEL_SHA and meta["script"] == sha(HERE/"full_vision_rgb.py")
        with Observation(scene.s) as io:
            pin = dict(scene=scene.s.pin, binding=io.binding, detector=meta, delay=delay, condition=condition,
                policy=rule, code={p.name:sha(p) for p in sorted(HERE.glob("full_vision*.py"))})
            cpu.put(folder/"binding.json", pin)
            for i in range(199):
                vehicle.arrive(i)
                tx = loop.world(scene, condition, i, vehicle.x)
                data, obs = loop.camera(io, tx)
                reply = client.push(i, data, obs["rgb"])
                u = vehicle.setpoint(i, reply["policy"]["target_mps"] if reply else None)
                row = dict(raw=i, delay=delay, observation=obs, received=reply, command_mps2=u,
                           speed_mps=vehicle.v, shift_m=vehicle.x)
                cpu.put(folder/f"raw{i:03}.json", row)
                rows.append(row)
                if i % 10 == 0 or i+1 in loop.STAGES:
                    print(rule, condition, delay, i, round(time.monotonic()-start, 1), vehicle.v,
                          vehicle.x, reply["policy"]["monocular_gap_m"] if reply else None, flush=True)
                if i+1 in loop.STAGES:
                    disk = [read(folder/f"raw{t:03}.json") for t in range(i+1)]
                    assert digest(rows) == digest(disk)
                    cpu.put(folder/f"stage{i+1:03}.json", dict(binding=digest(pin), n=i+1, trace=digest(rows)))
                if i+1 in (17, 100, 199):
                    audit.Follow = RULES[rule]
                    out, _ = audit.replicate(scene, condition, delay, i+1, rows)
                    out.update(binding=digest(pin), scope="additional diagnostic", policy=rule,
                               elapsed_s=time.monotonic()-start, condition=condition, delay=delay)
                    cpu.put(folder/f"audit{i+1:03}.json", out)
                    print("audit", i+1, out["geometry"], flush=True)
    finally:
        client.close()


if __name__=="__main__":
    rule, mode = sys.argv[1:3]
    if mode=="detector":
        rgb.Follow = RULES[rule]
        rgb.server()
    else:
        assert mode in ("brake","base") and int(sys.argv[3]) in (0,3,6)
        run(rule, int(sys.argv[3]), mode)
