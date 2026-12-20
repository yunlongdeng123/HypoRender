"""Verify the 11 real frozen-state GPU replays on CPU. No model or actuator calls.

Run on the experiment host, or run with --verify in a lightweight checkout
containing gpu_summary.json and the eleven small GPU JSON records.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

D = Path(__file__).resolve().parent
J = D.parent
sys.path.insert(0, str(J))
from run import Tracker

CASES = dict(recam="diff115/L1", keep="diff115/L1", forward="diff115/L1",
             off_current="diff115/L1", off_past="diff115/L1", off_both="diff115/L1",
             native="native115/L1", clean="clean115/L1", base="native115/base",
             intent="native115/L3", native_gate="gate115/L1")
PAIRS = ["off_both", "off_current", "off_past", "recam"]


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def validate():
    pre = read(D / "preflight.json")
    audit = read(D / "audit.json")
    assert sha(D / "audit.json") == pre["audit"]
    assert set(pre["inputs"]) == set(CASES)
    data, sources = {}, {}
    for arm, case in CASES.items():
        path = D / ("gpu_" + arm + ".json")
        rec = read(path)
        assert rec["source"] == audit["cases"][case]["source"]
        assert rec["arm"] == arm and rec["preflight"] == sha(D / "preflight.json")
        assert rec["fixed_states"] and not rec["closed_loop"] and rec["applied_actions"] == 0
        assert rec["model"] == pre["weights"]
        expected = pre["inputs"][arm]
        assert len(rec["steps"]) == len(expected)
        verified = {"off_current": 15, "off_both": 12, "off_past": 12, "keep": 15, "forward": 15}.get(arm, 20)
        assert rec["verified_steps"] == verified
        for j, (r, e) in enumerate(zip(rec["steps"], expected)):
            assert all(r[key] == e[key] for key in ("raw", "bgr", "active", "keep"))
            assert r["raw"] == j * 5 and np.shape(r["plan"]) == (6, 2) and np.isfinite(r["plan"]).all()
            assert [p["id"] for p in r["occ"]["instances"]] == r["motion_ids"]
            assert all(p["hit"] <= p["unweighted_hit"] <= r["occ"]["cells"] for p in r["occ"]["instances"])
            if j < verified:
                old = audit["cases"][case]["steps"][j]
                assert old["bgr"] == r["bgr"]
                assert r["emitted"]["match_id"] == old["match_id"]
                if "occ" in old:
                    assert r["occ"]["hit"] == old["occ"]["hit"][0]
                    assert abs(r["occ"]["peak"] - old["occ"]["peak"][0]) < 1e-6
        data[arm] = rec["steps"]
        sources[path.name] = dict(sha256=sha(path), forwards=len(rec["steps"]), verified_prefix=verified,
                                  peak_reserved_MiB=rec["peak_MiB"], episode=case)
    assert sum(len(v) for v in data.values()) == sum(pre["planned_forwards"].values()) == 208
    assert data["recam"][:15] == data["keep"][:15] == data["forward"][:15] == data["off_current"][:15]
    assert data["off_past"][:15] == data["off_both"][:15]
    assert data["off_past"][15]["bgr"] == data["recam"][15]["bgr"]
    assert data["off_current"][15]["bgr"] == data["off_both"][15]["bgr"]
    assert data["off_current"][15]["bgr"] != data["recam"][15]["bgr"]
    for j in range(15, 20):
        a, b, c = (data[k][j] for k in ("recam", "keep", "forward"))
        assert a["bgr"] == b["bgr"] == c["bgr"]
        assert a["id0"]["score"] == b["id0"]["score"] == c["id0"]["score"]
        assert a["plan"] == b["plan"] and a["motion_ids"] == b["motion_ids"] and a["occ"] == b["occ"]
        assert 0 not in a["motion_ids"] and 0 in c["motion_ids"]
        assert a["id0"]["miss"] == j - 14 and b["id0"]["miss"] == c["id0"]["miss"] == 0
    assert set(data["forward"][15]["motion_ids"]) - set(data["recam"][15]["motion_ids"]) == {0}
    return data, sources


def rounded(v):
    return round(float(v), 7)


def point(t, ident=0):
    # The fixed-cut-in trajectory follows ID 0. Use ID 7 only for the SMART-intent comparison.
    z = t["occ"]
    occ = next((p for p in z["instances"] if p["id"] == ident), None)
    n = t["emitted"]["nearest_box"]
    q = t["id0"] if ident == 0 else (n if n and n["id"] == ident else None)
    return dict(raw=t["raw"], tracked_id=ident, score=rounded(q["score"]) if q else None,
                error_m=rounded(q["error_m"]) if q else None,
                reason=q.get("reason", "forwarded") if q else "not_observed",
                label=q["label"] if q else None, miss=q.get("miss") if q else None,
                post=q.get("post", ident) if q else None,
                motion=ident in t["motion_ids"], match=t["emitted"]["status"],
                hit=z["hit"], total=z["cells"], target_id_hit=occ["hit"] if occ else None,
                target_id_unweighted_hit=occ["unweighted_hit"] if occ else None,
                target_id_peak=rounded(occ["peak"]) if occ else None)


def command(row, plan):
    tracker = Tracker()
    tracker.set_plan(plan, row["ego"], row["speed"])
    tracker.acc = row["accel"]
    tracker.steer = row["steer"]
    return tracker.command(row["ego"], row["speed"], 0., row["dt"])


def inputs():
    p = J / "work/diff115/L1/rollout.json"
    assert sha(p) == read(D / "gpu_recam.json")["source"]
    seq = read(p)["states"]
    return {str(i): dict(ego=seq[i]["actors"]["ego"], speed=seq[i]["speed"],
                         accel=seq[i-1]["applied"]["accel"], steer=seq[i-1]["applied"]["steer"],
                         dt=seq[i+1]["time_s"] - seq[i]["time_s"],
                         measured_accel=seq[i]["applied"]["accel"], measured_steer=seq[i]["applied"]["steer"])
            for i in range(60, 96, 5)}


def comparison(a, b, row):
    left, right = (command(row, s["plan"]) for s in (a, b))
    assert a["raw"] == b["raw"]
    assert abs(left["accel"]-row["measured_accel"]) < 1e-8 and abs(left["steer"]-row["measured_steer"]) < 1e-8
    delta = np.asarray(b["plan"]) - np.asarray(a["plan"])
    dist = np.linalg.norm(delta, axis=1)
    return dict(raw=a["raw"], added_ids=sorted(set(b["motion_ids"])-set(a["motion_ids"])),
                removed_ids=sorted(set(a["motion_ids"])-set(b["motion_ids"])),
                waypoint_delta_m=[rounded(x) for x in dist], first3_max_m=rounded(max(dist[:3])),
                longitudinal_delta_m=[rounded(x) for x in delta[:, 1]],
                accel_before=rounded(left["accel"]), accel_after=rounded(right["accel"]),
                delta_accel=rounded(right["accel"]-left["accel"]),
                steer_before=rounded(left["steer"]), steer_after=rounded(right["steer"]))


def summary(ctrl):
    data, sources = validate()
    controls = [comparison(data["recam"][j], data["forward"][j], ctrl[str(j*5)]) for j in range(15, 20)]
    cases = {k: point(data[k][15], 7 if k == "intent" else 0) for k in CASES}
    ablation = {}
    for k in PAIRS:
        p = data[k][15]
        ablation[k] = dict(history_recam=k in ("off_current", "recam"), current_recam=k in ("off_past", "recam"),
                           raw075=cases[k], vs_recam=comparison(data["recam"][15], p, ctrl["75"]))
    by_frame = {k:[point(t, 7 if k == "intent" else 0) for t in data[k] if t["raw"] >= (40 if k=="recam" else 60)]
                for k in CASES if not k.startswith("off_")}
    return dict(phase="fixed-trajectory GPU replays and CPU first-command diagnostics",applied_actions=0,
                closed_loop=False, policy_forwards=sum(r["forwards"] for r in sources.values()),
                identical_prefix_forwards=sum(r["verified_prefix"] for r in sources.values()), inputs=sources,
                policy_version=read(D/"preflight.json")["weights"],
                source_checksums={f.name:sha(f) for f in (Path(__file__),J/"run.py",J/"world.py",D/"preflight.json")},
                raw075=cases, temporal_rgb=ablation, series=by_frame,
                gate_intervention=dict(reference="recam", low_keep_only="keep", low_keep_and_motion="forward",
                    threshold_raw=75, low_threshold=.12, default_threshold=.35, global_id_threshold=True,
                    keep_only_plan_and_occ_unchanged=True, effects=controls),
                control_inputs=ctrl, units=dict(accel="m/s^2", steer="rad", time="s", waypoints="m"),
                interpretation="Fixed states. Each first command uses the original previous applied control. "
                "The lower thresholds apply to every track. Additional IDs change after raw075. "
                "Unweighted hits use the same head output before score multiplication, with no rerun. "
                "Actor association is for evaluation only. ID 7 is used in the SMART-intent comparison.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    dest = D / "gpu_summary.json"
    old = read(dest) if args.verify else None
    out = summary(old["control_inputs"] if args.verify else inputs())
    if args.verify:
        assert old == out
    elif dest.exists():
        assert read(dest) == out
    else:
        with dest.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(out, fp, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    print("Verified",out["policy_forwards"],"frozen GPU steps across",len(out["inputs"]),"arms. No new actions.")
