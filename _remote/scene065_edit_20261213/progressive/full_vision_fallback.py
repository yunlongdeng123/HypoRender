"""Online R11 speed-setpoint guard. CPU verification reads the two sealed runs.

Run in full_vision01 with CUDA_VISIBLE_DEVICES empty under drivingeditor.
The --detector child has exactly the original binary RGB pipe as its input.
"""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from full_vision_guard import TimeBuffer
import full_vision_rgb as rgb

ROOT = Path(__file__).resolve().parent
PINS = {
    "tri_full_vision.json":"99903aaa9d6b791a7a6c99e0b27f4a3c641b4a299c911695b762ce213c8f58ec",
    "tri_full_vision_guard.json":"836e4dcab0b164fa1e4d07c175419e3f0945da7bcc7fefc766c0d0a477ef07a5",
    "guard_cold.json":"0da5902f32b503b5f411f579319b7dedb4250649f08b8d736497e4aead4c47dc"}


class Monotone:
    """One instance per stream. Never raise the speed target on a missed lead.

    No image, camera name, actor ID, physical quantity or future signal enters
    the limiter. The producer may also call lost() once per timed-out packet.
    """
    def __init__(self):
        self.policy = TimeBuffer()
        self.last = 0.

    def act(self, detections):
        result = self.policy.act(detections)
        wanted = result["target_mps"]
        if result["reason"] in ("short_memory", "degraded_stop"):
            result["target_mps"] = min(self.last, wanted)
        self.last = result["target_mps"]
        return result

    def lost(self):
        return self.act([])


def probe(p, io, old):
    from full_vision_loop import VIS, camera, world, digest, read, sha
    branch, delay = old["branch"], old["delay"]
    folder = ROOT/f"trial_buffer_{branch}_{delay}"
    end = old["samples"][-1]["raw"]
    proc = subprocess.Popen([str(VIS), "-Bu", str(Path(__file__).resolve()), "--detector"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT)
    original, timeout = TimeBuffer(), Monotone()
    try:
        assert json.loads(proc.stdout.readline()) == read(folder/"binding.json")["detector"]
        def send(data):
            proc.stdin.write(data)
            proc.stdin.flush()
            reply = json.loads(proc.stdout.readline())
            step = 320*480*3
            assert len(data) == step*3
            assert reply["rgb"] == [hashlib.sha256(data[i:i+step]).hexdigest() for i in range(0,len(data),step)]
            return reply
        def good(j):
            row = read(folder/f"raw{j:03}.json")
            target = read(folder/f"raw{j+delay:03}.json")["received"]
            pixels, obs = camera(io,world(p,branch,j,row["shift_m"]))
            assert obs == row["observation"]
            response = send(pixels)
            assert response["rgb"] == target["rgb"] and target["input_raw"] == j
            assert response["detections"] == target["detections"]
            act = response["policy"]
            assert act == original.act(response["detections"]) == timeout.act(response["detections"])
            assert act["reason"] == "follow"
            if j >= end:
                assert act == target["policy"]
            return dict(raw=j, delivered_at=j+delay, image_sha256=digest(response["rgb"]),
                        action_sha256=digest(act), target_mps=act["target_mps"])
        before = [good(j) for j in range(end-2,end+1)]
        prev = before[-1]["target_mps"]
        assert prev == old["final_actual_target_mps"]
        base, safe, reasons = [], [], []
        for tick in range(3):
            # Physical world and camera time stay frozen for this input fault test.
            reply = send(bytes(3*320*480*3))
            assert not reply["detections"]
            raw = original.act(reply["detections"])
            guarded = reply["policy"]
            assert guarded == timeout.lost()
            assert {**raw, "target_mps":min(prev, raw["target_mps"])} == guarded
            old_v, next_v = raw["target_mps"], guarded["target_mps"]
            assert 0. <= next_v <= prev
            base.append(old_v)
            safe.append(next_v)
            reasons.append(guarded["reason"])
            prev = next_v
        assert base == old["fallback_target_mps"]
        assert reasons == ["short_memory","short_memory","degraded_stop"] and safe[-1] == 0.
        after = [good(j) for j in range(end+1,end+4)]
        return dict(branch=branch, delay=delay, before=before, old_targets_mps=base,
                    limited_targets_mps=safe, reasons=reasons, after=after,
                    timeout_path_same=True, restored_next_three_actions_exact=True)
    finally:
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0


def verify():
    from full_vision_loop import Plans, Observation, cpu, sha, digest, read
    cpu.cpu()
    def pinned():
        assert all(sha(ROOT/name)==v for name,v in PINS.items())
    pinned()
    report = read(ROOT/"tri_full_vision_guard.json")
    replay = {}
    for key, score in report["streams"].items():
        branch, delay = key.split("_d")
        folder = ROOT/f"trial_buffer_{branch}_{delay}"
        rows = [read(folder/f"raw{i:03}.json") for i in range(199)]
        assert score["trace_sha256"] == digest(list(map(digest,rows)))
        policy = Monotone()
        actions = []
        for i,row in enumerate(rows):
            frame = row["received"]
            assert (frame is None) == (i < int(delay))
            if frame is not None:
                assert frame["input_raw"] == i-int(delay)
                assert frame["rgb"] == rows[frame["input_raw"]]["observation"]["rgb"]
                action = policy.act(frame["detections"])
                assert action == frame["policy"] and action["reason"] == "follow"
                actions.append(action)
        replay[key] = dict(frames=len(rows), packets=len(actions), sha256=digest(actions),
                           changed_actions=0, trace=score["trace_sha256"])
    assert sum(t["packets"] for t in replay.values())==1176
    old = read(ROOT/"guard_cold.json")
    p = Plans()
    with Observation(p.s) as io:
        tests = [probe(p,io,t) for t in old["tests"]]
    changes = []
    for k in ("old_targets_mps","limited_targets_mps"):
        increments = []
        for test in tests:
            speeds = [test["before"][-1]["target_mps"],*test[k]]
            increments.append(max(b-a for a,b in zip(speeds,speeds[1:])))
        changes.append(dict(episodes_with_increase=sum(x>0 for x in increments),
                            peak_increase_mps=max(0.,max(increments))))
    assert changes[1]["episodes_with_increase"]==0
    pinned()
    out = ROOT/"tri_full_vision_fallback.json"
    doc = dict(schema="scene065.r11.fallback.v1", verified=True, source=sha(__file__),
               original_receipts=PINS, normal_action_replay=replay,
               image_test=dict(healthy_triples=24, black_triples=12, cold_start_history=3,
                               restored_actions=12, before=changes[0], after=changes[1], trials=tests),
               guard="v_target = min(previous issued target, current nominal target) on missed lead only",
               limitations=["Software guard, not installed in the sealed runs",
                            "No actuator or physical state advances during black-frame injection",
                            "No change to clearance measurements, detector or braking distance"],
               training=0, gpu_calls=0)
    cpu.put(out,doc)
    print(sha(out),changes,flush=True)


if __name__ == "__main__":
    if sys.argv[1:]==["--detector"]:
        rgb.Follow = Monotone
        rgb.server()
    else:
        assert not sys.argv[1:]
        verify()
