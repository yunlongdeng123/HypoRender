"""SMART-only causality controls. Synthetic ego interventions, no camera or UniAD."""
import hashlib
import math
import time
from pathlib import Path

import history
import numpy as np

def logged(engine, end):
    h = history.build(engine.scene, end)
    return [dict(raw=end - 10 + j, actors={
        engine.names[t["id"]]: [t["states"][j][i] for i in (0, 1, 3)]
        for t in h["tracks"] if engine.names[t["id"]] in ("ego", "a3", "a17")})
        for j in range(11)]

def rollout(engine, seed, level, accel, begin=10, end=30):
    seq = logged(engine, begin)
    anchor = np.asarray(seq[-1]["actors"]["ego"])
    v0 = np.linalg.norm(anchor[:2] - np.asarray(seq[-2]["actors"]["ego"])[:2]) * 10
    records = []
    for raw in range(begin, end, 5):
        req = dict(history=seq, seed=seed, level=level)
        t0 = time.perf_counter()
        out = engine.step(req)
        assert out["ok"] and not out["cuda_initialized"]
        records.append(dict(raw=raw, a3_token=out["decisions"]["a3"]["token"],
                            a3_logits=out["decisions"]["a3"]["logits_sha256"],
                            a17=out["decisions"].get("a17"),
                            input_sha=out["history_sha256"], steps_sha=out["steps_sha256"],
                            observed=out["observed"], unanchored=out["unanchored"],
                            time_s=round(time.perf_counter()-t0, 4)))
        assert out["history_range"] == [raw - 10, raw]
        for i, msg in enumerate(out["steps"]):
            assert msg["raw"] == raw+i+1
            t = (raw+i+1-begin)/10
            actors = msg["actors"].copy()
            assert set(actors) == ({"a3"} if level == "L2" else {"a3","a17"})
            distance = v0*t + .5*accel*t*t
            actors["ego"] = (anchor+distance*np.array([math.cos(anchor[2]), math.sin(anchor[2]), 0])).tolist()
            if level == "L2":
                # Prescribed path from measured initial conditions, no feedback.
                q = min(1., t/3.5)
                phase = q**3*(10-15*q+6*q*q)
                dy = 3.25*phase
                shift_rate = 3.25*30*q*q*(1-q)**2/3.5
                x,y,yaw = seq[10]["actors"]["a17"]
                actors["a17"] = [x + 9.9*t - .75*t*t, y + .08*t + dy,
                                 yaw + math.atan2(shift_rate, 9.9 - 1.5*t)]
            seq.append(dict(raw=msg["raw"], actors=actors))
    summary = {}
    for actor in ("ego","a3","a17"):
        xyh = np.asarray([fr["actors"][actor] for fr in seq[9:]])
        vel = np.diff(xyh[:,:2],axis=0)*10
        acc = np.linalg.norm(np.diff(vel,axis=0),axis=1)*10
        assert np.isfinite(xyh).all()
        summary[actor] = dict(end=xyh[-1].tolist(), displacement=(xyh[-1,:2]-xyh[1,:2]).tolist(),
            peak_accel_mps2=float(acc.max()), peak_yaw_rate=float(np.max(abs(np.diff(xyh[:,2])))*10))
    return dict(level=level, seed=seed, ego_accel=accel, begin=begin, end=end,
                records=records, summary=summary), seq

def check(engine):
    seed = 17
    def req(raw, level="L3"):
        return dict(history=logged(engine, raw), seed=seed, level=level)
    probes = []
    reports = []
    for raw in [10,25,40,55]:
        a = engine.step(req(raw))
        b = engine.step(req(raw, "L2"))
        assert a["decisions"]["a3"] == b["decisions"]["a3"]
        assert all(x["actors"]["a3"] == y["actors"]["a3"] for x,y in zip(a["steps"], b["steps"]))
        if raw == 10:
            replay = a
        probes.append({k:v for k,v in a.items() if k != "steps"})
    broken = req(10)
    broken["history"][-1]["raw"] = 15
    try:
        engine.step(broken)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonconsecutive history was accepted")
    narrow = req(10)
    original = engine.scene
    try:
        engine.scene = dict(original, frames=original["frames"][:11])
        assert engine.step(narrow) == replay
    finally:
        engine.scene = original
    for level in ("L2", "L3"):
        arms = [rollout(engine, seed, level, accel) for accel in (0., -3.)]
        records = [x[0]["records"] for x in arms]
        assert records[0][0]["steps_sha"] == records[1][0]["steps_sha"]
        def first_change(key):
            return next((r["raw"] for r,s in zip(*records) if r[key] != s[key]), None)
        first = {}
        for name in ("a3", "a17"):
            distances = [np.linalg.norm(np.asarray(a["actors"][name])[:2] - np.asarray(b["actors"][name])[:2])
                         for a,b in zip(arms[0][1], arms[1][1])]
            first[name] = dict(first_xy_diff=next((i for i,d in enumerate(distances) if d>1e-5), None),
                               peak_xy_diff_m=float(max(distances)))
        reports.append(dict(level=level, first_input_diff=first_change("input_sha"),
                            first_a3_logits_diff=first_change("a3_logits"),
                            first_a3_token_diff=first_change("a3_token"), positions=first,
                            arms=[x[0] for x in arms]))
    assert replay == engine.step(req(10))
    return dict(kind="CPU SMART probes with analytic ego controls", frames_per_block=5,
                source_sha=hashlib.sha256(Path(__file__).with_name("server.py").read_bytes()).hexdigest(),
                check_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                model_sha=engine.model.sha256, same_a3_given_same_input=True,
                invalid_history_rejected=True, four_isolated=probes, branches=reports,
                future_observations_removed_equal=True, warm_restart_equal=True)
