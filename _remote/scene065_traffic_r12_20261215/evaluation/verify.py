"""Audit saved files in a separate process. Recompute controls and geometry from recorded states."""
import argparse
import json
from math import sqrt, cos, sin
from pathlib import Path
from engine import Simulator
from engine.geometry import Road
from engine.world import digest, ROOT
from .measure import require
from .run import sha, write


def audit(path):
    def read(name):
        return json.loads((path / name).read_text(encoding="utf8"))

    result = read("summary.json")
    cfg = read("configuration.json")
    require(cfg == result["config"], "Parameters changed")
    for f, h in result["sources"].items():
        require(sha(ROOT / f) == h, "Different simulator code: " + f)
    require(sha(path / "R12_pass.json") == result["r12_gate_sha256"], "Missing R12 verification")
    require(sha(path / "viewer.json") == result["viewer_sha256"], "Different viewer data")
    gate = read("R12_pass.json")
    require(
        gate["verified"]
        and gate["blocked_ego_equal"]
        and set(gate["cases"]) == {k for k in result["cases"] if not k.startswith("R17-")},
        "Stage order",
    )
    road = Road()
    view = read("viewer.json")
    require(view["meta"] == road.meta and view["lines"] == road.lines, "Wrong scene")
    data = {r["id"]: r for r in view["cases"]}
    require(set(data) == set(result["cases"]) and len(data) == len(view["cases"]), "Case list")
    p = cfg["policy"]
    state_count = n_comparisons = n_observations = n_idm = n_restore = n_commands = 0
    err = gap_err = 0.0
    traces = {}
    for name, metadata in result["cases"].items():
        require(sha(path / (name + ".json")) == metadata["sha256"], "Evidence hash " + name)
        run = traces[name] = read(name + ".json")
        require(
            data[name] == {k: v for k, v in run.items() if k != "steps"}, "Display mismatch " + name
        )
        key = ("four" if len(run["actors"]) == 4 else "three") + "-" + str(run["delay"])
        anchor = read(key + ".snapshot.json")
        require(digest(anchor) == result["snapshots"][key], "Snapshot hash")
        mid = read(name + ".mid.json")
        fresh = Simulator(road=road, cfg=cfg, rear="a0" in run["actors"])
        fresh.restore(anchor).intervene("a20", run["scenario"])
        if run["reference"]:
            locked = "a9" if run["group"] == "阻断" else "a0"
            fresh.lock_reference(locked, traces[run["reference"]])
        require(fresh.frame() == run["frames"][0], "Anchor or controller mismatch")
        replay_prefix = fresh.run(mid["t"])
        require(
            digest(fresh.snapshot()) == digest(mid)
            and replay_prefix["steps"] == run["steps"][: mid["k"]]
            and replay_prefix["frames"] == run["frames"][: mid["k"] + 1],
            "Prefix recovery mismatch",
        )
        m = metadata["restored_at_step"]
        require(mid["k"] == m, "Checkpoint index")
        replay = fresh.restore(mid).run()
        require(
            replay["frames"] == run["frames"][m:]
            and replay["steps"] == run["steps"][m:]
            and digest(fresh.snapshot()) == metadata["final_digest"],
            "Independent resume " + name,
        )
        n_restore += len(replay["steps"])
        frames = run["frames"]
        state_count += len(frames)
        for f in frames:
            for n, c in f["cars"].items():
                pose = road.pose(n, c["s"])
                require(
                    all(v == c[k] for k, v in pose.items())
                    and c["on_road"]
                    and road.on_road(n, c["s"]),
                    "Map drift",
                )
                if c["lead"]:
                    l = f["cars"][c["lead"]]
                    # Directly project all four leader corners onto the back vehicle's forward axis.
                    X, Y = cos(c["yaw"]), sin(c["yaw"])
                    corners = []
                    for a in (-0.5, 0.5):
                        for b in (-0.5, 0.5):
                            u, w = a * l["length"], b * l["width"]
                            x = l["x"] + u * cos(l["yaw"]) - w * sin(l["yaw"])
                            y = l["y"] + u * sin(l["yaw"]) + w * cos(l["yaw"])
                            corners.append((x - c["x"]) * X + (y - c["y"]) * Y)
                    gap_err = max(gap_err, abs(min(corners) - c["length"] / 2 - c["gap"]))
                    n_comparisons += 1
        for k, row in enumerate(run["steps"]):
            prev = frames[k]["cars"]
            for j, n in enumerate(run["actors"]):
                n_commands += 1
                q = row["commands"][n]
                if q["mode"] == "external":
                    require(n == "a20" and q["obs"] is None, "Invalid external signal")
                    acts = cfg["profiles"][run["scenario"]]["commands"]
                    expected = next((a for t, a in reversed(acts) if t <= row["t"]), 0.0)
                    if prev[n]["v"] == 0:
                        expected = max(0.0, expected)
                elif q["mode"] == "reference":
                    require(n in ("a9", "a0") and q["obs"] is None, "Reference identity")
                    expected = traces[run["reference"]]["steps"][k]["commands"][n]["a"]
                else:
                    offset = run["delay"] if n == "ego" else p["delay_steps"]
                    obs = q["obs"]
                    if k < offset:
                        require(obs is None and q["a"] == 0.0, "Delay warmup")
                        continue
                    old = frames[k - offset]["cars"]
                    front = run["actors"][j - 1]
                    require(
                        obs["k"] == k - offset
                        and obs["lead"] == front
                        and obs["gap"] == old[n]["gap"]
                        and obs["v"] == old[n]["v"]
                        and obs["lead_s"] == old[front]["s"]
                        and obs["lead_v"] == old[front]["v"],
                        "Controller used nonlocal data",
                    )
                    n_observations += 1
                    if q["mode"] == "follow":
                        v = old[n]["v"]
                        target = p["standstill"] + v * (
                            p["headway"]
                            + max(0.0, v - old[front]["v"]) / sqrt(4 * p["amax"] * p["comfort"])
                        )
                        raw = p["amax"] * (
                            1 - (v / p["desired"]) ** 4 - target ** 2 / max(0.25, old[n]["gap"]) ** 2
                        )
                        expected = min(p["amax"], max(-p["max_brake"], raw))
                        n_idm += 1
                        if (
                            not k
                            or row["commands"][n]["mode"] != run["steps"][k - 1]["commands"][n]["mode"]
                        ):
                            require(
                                old[front]["s"] >= p["release_distance"]
                                and all(
                                    frames[r]["cars"][n]["gap"] > frames[r - 1]["cars"][n]["gap"] + 1e-9
                                    for r in range(k - offset - p["growth_steps"] + 1, k - offset + 1)
                                ),
                                "Release condition",
                            )
                    else:
                        require(q["mode"] == "hold", "Policy identity")
                        expected = -p["comfort"] if prev[n]["v"] > 0 else 0.0
                err = max(err, abs(expected - q["a"]))
    require(err < 1e-10 and gap_err < 1e-10 and state_count == result["states"], "Replay audit")
    comparisons = {}
    for target, pair in result["pairs"].items():
        left = traces[pair["reference"]]
        right = traces[target]
        for n, values in pair["delta"].items():
            first = next(
                (
                    a["t"]
                    for a, b in zip(left["steps"], right["steps"])
                    if abs(a["commands"][n]["a"] - b["commands"][n]["a"]) > 1e-10
                ),
                None,
            )
            motion = next(
                (
                    a["t"]
                    for a, b in zip(left["frames"], right["frames"])
                    if a["t"] == b["t"] and abs(a["cars"][n]["s"] - b["cars"][n]["s"]) > 1e-10
                ),
                None,
            )
            require(first == values["first_action"] and motion == values["first_motion"], "Event time")
        comparisons[target] = pair["reference"]
    return dict(
        passed=True,
        summary_sha256=sha(path / "summary.json"),
        verified_states=state_count,
        branch_count=len(data),
        cold_restored_steps=n_restore,
        controls=n_commands,
        delayed_samples=n_observations,
        idm_actions=n_idm,
        max_action_error_mps2=err,
        projected_gap_checks=n_comparisons,
        max_gap_error_m=gap_err,
        comparisons=comparisons,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    receipt = audit(args.run)
    write(args.run / "independent_audit.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False))
