"""Join full R11 traces and distinguish physical validity from diagnostic playback.

Reproduction: put full_vision*.py into an isolated sibling of full_state02.
With CUDA_VISIBLE_DEVICES empty and CPU numerical threads = 1, use
/root/autodl-tmp/envs/drivingeditor/bin/python -Bu for each command:
  full_vision_loop.py --branch brake
  full_vision_loop.py --branch base
  full_vision_assess.py 17
  full_vision_assess.py 199 --paired
  full_vision_trial.py buffer brake 0
  full_vision_verify.py
  full_vision_report.py
All results are immutable and evaluator scripts are only CPU consumers.
"""
from pathlib import Path
import contextlib
import io
import math
from full_vision_assess import HERE, digest, sha, read, cpu, overlap, stats
import full_vision_guard as guard


def safety(row):
    contacts = row["geometry"]["actor_checks"]
    earliest = min(((t,key,g["affected_actor"]) for g in contacts
                    for key,t in g["substep_contacts"].items()), default=None)
    n = int(math.ceil(earliest[0])) if earliest else row["frames"]
    def nearest_distance(key):
        series = row["series"][key][:n]
        valid = [(v,i) for i,v in enumerate(series) if v is not None]
        if not valid:
            return None
        value, idx = min(valid)
        return dict(metres=value, raw=idx, frames=len(valid))
    for k in ("front_gap_m", "rear_gap_m"):
        assert len(row["series"][k]) == row["frames"]
    return dict(contact=earliest is not None, first_contact_raw=earliest[0] if earliest else None,
                first_contact_pair=list(reversed(earliest[1:])) if earliest else [],
                valid_precontact_raws=n, after_contact_diagnostic_only=row["frames"]-n,
                last_whole_raw_before_contact=n-1, front_min_whole_frame_precontact=nearest_distance("front_gap_m"),
                rear_min_whole_frame_precontact=nearest_distance("rear_gap_m"),
                certified=all(r["no_contact_certified"] for r in contacts),
                valid_fallback_steps={k:[i for i in ids if i<n] for k,ids in row["misses"].items()})


def diagnostic():
    folder = HERE/"trial_buffer_brake_0"
    receipt = read(folder/"binding.json")
    assert all(sha(HERE/name) == h for name,h in receipt["code"].items())
    rows = [read(folder/f"raw{i:03}.json") for i in range(199)]
    for i in (4,17,199):
        check = read(folder/f"stage{i:03}.json")
        assert check["trace"] == digest(rows[:i]) and check["binding"] == digest(receipt)
    score = read(folder/"audit199.json")
    assert score["frames"]==199 and score["trace_sha256"]==digest([digest(r) for r in rows])
    assert score["binding"] == digest(receipt)
    return dict(method="lowest plausible box with 3 px tie + 1 s braking allowance",
                separate_trial=True, matched_unedited=False, delays=[0], safety=safety(score),
                receipt=receipt, stream=score, source_sha256=sha(folder/"audit199.json"))


def main():
    paired = HERE/"assessment_199_paired.json"
    data = read(paired)
    assert data["complete_pair"] and data["verified"] and set(data["streams"]) == {
           f"{k}_d{d}" for k in ("base","brake") for d in (0,3,6)}
    for name, stream in data["streams"].items():
        stream["safety"] = safety(stream)
        d = int(name[-1])
        assert stream["accepted_inputs"] == 199-d
        assert stream["decisions_executed"] == 188
        assert stream["warmup_count"] == d and stream["series"]["input_raw"] == [None]*d+list(range(199-d))
        assert stream["matched_observation_hashes"] and stream["actuator_replayed"]
        assert stream["calibrated_times"] == 597
    for d, row in data["paired_effects"].items():
        t = [data["streams"][f"{branch}_d{d}"]["safety"]["first_contact_raw"] for branch in ("base","brake")]
        row.update(base_first_contact_raw=t[0], brake_first_contact_raw=t[1],
                   contact_advance_s=None if None in t else round(.1*(t[0]-t[1]), 5))
        if None not in t:
            assert row["first_actual_acceleration_difference_raw"] < min(t)
    cold = read(HERE/"cold.json")
    assert cold["verified"] and cold["rendered_triples"] == 12 and cold["script"] == sha(HERE/"full_vision_verify.py")
    for run in cold["trials"]:
        key = run["branch"]+"_d"+str(run["delay"])
        for sample in run["views"]:
            assert digest(sample["rgb"]) == data["streams"][key]["series"]["triple_rgb_sha256"][sample["raw"]]
    with contextlib.redirect_stdout(io.StringIO()):
        offline = guard.compare(HERE, 75)
    data["diagnostic"] = diagnostic()
    data["offline_association"] = offline
    data["cold_readback"] = cold
    data["remote_receipts"] = {p.name:sha(p) for p in (paired, HERE/"cold.json", HERE/"assessment_017_brake.json")}
    data["sources"] = {p.name:sha(p) for p in sorted(HERE.glob("full_vision*.py"))}
    data["accounting"] = dict(visual_episodes=6, synchronous_triples=6*199,
        unique_renders_per_raw_across_matching_delay_states=sum(
        data["profile"][branch]["stages"][-1]["actual_triples"] for branch in data["branch_order"]),
        policy_input_triples=sum(r["accepted_inputs"] for r in data["streams"].values()),
        commands_applied=sum(r["decisions_executed"] for r in data["streams"].values()),
        diagnostic_episodes=1, diagnostic_triples=199, additional_cold_triples=cold["rendered_triples"])
    data["visual_policy_safety_pass"] = all(r["safety"]["certified"] for r in data["streams"].values())
    data["limitations"].extend(["The world continues kinematically after contact only for fault analysis",
        "The buffer diagnostic changed both association and time allowance and is not a matched delayed pair",
        "Controller logic and sensor coverage are evaluated separately from driving success"])
    out = HERE/"tri_full_vision.json"
    cpu.put(out, data)
    print(sha(out), out.stat().st_size, data["accounting"], flush=True)


if __name__ == "__main__":
    main()
