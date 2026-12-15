"""R11 guarded closed-loop six-way matched evaluation, independent of first release.

Run full_vision_trial.py buffer {brake,base} {0,3,6} once per pair, after
full_vision_report.py's initial diagnostic using the existing brake/0 stream.
Use this report only after all six immutable traces have been verified.
"""
from full_vision_assess import HERE, digest, sha, read, cpu, pairs, first, Plans, MODEL_SHA
from full_vision_guard import TimeBuffer
from full_vision_report import safety


def tail(values):
    assert len(values)==199
    tail = values[179:]
    return dict(raw198=tail[-1], mean=sum(tail)/20, low=min(tail), high=max(tail))


def load(p, branch, delay):
    folder = HERE/f"trial_buffer_{branch}_{delay}"
    bind = read(folder/"binding.json")
    assert bind["binding"]==cpu.binding() and bind["scene"]==p.s.pin
    assert bind["detector"]["weights"]==MODEL_SHA and bind["detector"]["script"]==sha(HERE/"full_vision_rgb.py")
    assert all(sha(HERE/file)==h for file,h in bind["code"].items())
    assert bind["policy"]=="buffer" and bind["condition"]==branch and bind["delay"]==delay
    rows = [read(folder/f"raw{i:03}.json") for i in range(199)]
    for n in (4,17,199):
        proof = read(folder/f"stage{n:03}.json")
        assert digest(rows[:n])==proof["trace"] and digest(bind)==proof["binding"]
    audit = read(folder/"audit199.json")
    assert digest(bind)==audit["binding"] and audit["trace_sha256"]==digest(list(map(digest, rows)))
    assert audit["matched_observation_hashes"] and audit["actuator_replayed"]
    assert audit["accepted_inputs"] == 199-delay and audit["decisions_executed"] == 188
    agent = TimeBuffer()
    commands, targets, speed, offset, views, decel = [], [], [], [], [], []
    for i, row in enumerate(rows):
        incoming = row["received"]
        assert row["raw"]==i and row["delay"]==delay
        assert (incoming is None)==(i<delay)
        if incoming:
            assert incoming["input_raw"]==i-delay
            assert incoming["rgb"]==rows[i-delay]["observation"]["rgb"]
            assert agent.act(incoming["detections"])==incoming["policy"]
        commands.append(row["command_mps2"])
        targets.append(incoming["policy"]["target_mps"] if incoming else None)
        speed.append(row["speed_mps"])
        offset.append(row["shift_m"])
        views.append(digest(row["observation"]["rgb"]))
        decel.append(None if i<2 else (speed[i]-speed[i-1])*1.e6/(p.s.stamps[i]-p.s.stamps[i-1]))
    assert views==audit["series"]["triple_rgb_sha256"]
    audit["safety"] = safety(audit)
    front, rear = [audit["series"][k] for k in ("front_gap_m","rear_gap_m")]
    audit["last_20_samples"] = dict(front_a9_m=tail(front), rear_a0_m=tail(rear),
        ego_speed_mps=tail(speed), position_m_relative_to_log=tail(offset),
        below_005_mps_from_raw=first(i>=10 and max(speed[i:])<.05 for i in range(199)))
    audit["receipts"] = dict(binding=bind, score_sha256=sha(folder/"audit199.json"))
    return audit, dict(speed=speed, shift=offset, command=commands, target=targets, rgb=views, decel=decel)


def main():
    p = Plans()
    ref_path = HERE/"tri_full_vision.json"
    old = read(ref_path)
    assert old["complete_pair"] and old["verified"]
    out = dict(schema="scene065.r11.cpu.buffer.v1", remote=str(HERE), checkpoint=old["checkpoint"],
        pin=p.s.pin, cameras=old["cameras"], protected_input=old["protected_input"],
        controls="Same handover, actuator, traffic, random-free detector and three delays as the failed control",
        corrections=["select near boxes by lower image edge before confidence tie-breaking",
                     "reserve one second of travel plus v squared over twice 1.25 m/s^2 before the target gap"],
        paired=True, initial_report_sha256=sha(ref_path), source=sha(__file__),
        steps=199, streams={}, paired_effects={}, same_initial_exposures=True, recam=False, gpu_calls=0,
        scoring="Physical 2 m screen unchanged. Last 20 samples raw179–198. Below 0.05 m/s is descriptive.",
        limitations=["Two changes in one controller; closed-loop effects cannot be assigned to either change alone",
                     "Scene-specific development comparison using native 35K tri-camera observations",
                     "After-contact states are diagnostic only. No rear camera, a0 annotated from raw050"])
    for d in (0,3,6):
        arms = []
        for branch in ("base","brake"):
            key = f"{branch}_d{d}"
            stream, effect = load(p,branch,d)
            assert stream["series"]["triple_rgb_sha256"][:11]==old["streams"][key]["series"]["triple_rgb_sha256"][:11]
            if key=="brake_d0":
                assert stream["trace_sha256"]==old["diagnostic"]["stream"]["trace_sha256"]
            out["streams"][key]=stream
            arms.append(effect)
        change = pairs(*arms,d)
        base = out["streams"][f"base_d{d}"]["last_20_samples"]
        brake = out["streams"][f"brake_d{d}"]["last_20_samples"]
        change["final_front_gap_change_m"]=brake["front_a9_m"]["raw198"]-base["front_a9_m"]["raw198"]
        change["final_rear_gap_change_m"]=brake["rear_a0_m"]["raw198"]-base["rear_a0_m"]["raw198"]
        change["final_20_mean_displacement_change_m"]=(
            brake["position_m_relative_to_log"]["mean"]-base["position_m_relative_to_log"]["mean"])
        out["paired_effects"][str(d)] = change
    out["all_contact_free_certified"] = all(r["safety"]["certified"] for r in out["streams"].values())
    out["all_gap_screen_2m_pass"] = all(r["geometry"]["gap_screen_2m"] for r in out["streams"].values())
    out["sampler"] = dict(triple_states=6*199, received_triples=sum(
        r["accepted_inputs"] for r in out["streams"].values()), executed_commands=6*188,
        overlaps_previous_diagnostic_states=199)
    out["verified"] = True
    dst=HERE/"tri_full_vision_guard.json"
    cpu.put(dst,out)
    print(sha(dst), dst.stat().st_size, out["all_contact_free_certified"], out["all_gap_screen_2m_pass"])


if __name__=="__main__":
    main()
