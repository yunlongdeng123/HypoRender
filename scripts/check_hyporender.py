"""Verify the lightweight experiment receipts without importing the simulator or torch."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("baseline","brake_a9","start_a20","replay_ego","replay_a9","delete_a3","restore")
CAMS = ("front_left","front","front_right")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path, expected=None):
    data = path.read_bytes()
    require(expected is None or sha256(data).hexdigest() == expected, path)
    return json.loads(data)


def verify(folder):
    summary = load(folder/"summary.json")
    resources = load(folder/"resources.json")
    require(not summary["cuda_initialized"] and not summary["training_updates"] and
            not summary["offline_recam"] and resources["exit_code"] == 0, "not a completed CPU run")
    for event in ("oom","oom_kill"):
        require(resources["before"][event] == resources["after"][event], event)
    require(resources["min_headroom_bytes"] >= resources["reserve_bytes"] and
            summary["peak_rss_kib"] * 1024 < resources["max_rss_bytes"], "memory guard")
    for name, expected in summary["source_sha256"].items():
        path = ROOT/"motion_proj/hyporender"/name
        require(path.parent == ROOT/"motion_proj/hyporender" and path.suffix == ".py", name)
        require(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected, name)
    runs = {}
    frames = decisions = 0
    max_xy_error = 0.
    for key in NAMES:
        filename = key+".json"
        rows = load(folder/filename, summary["records_sha256"][filename])
        runs[key] = rows
        total = summary["totals"][key]
        require(len(rows) == total["states"] == total["decisions"]+1, key)
        for i,row in enumerate(rows):
            label = f"{key}/{i}"
            frames += 1
            require(row["step"] == i and row["raw"] == 70+i and
                    abs(row["time_s"]-i*.1) < 1e-9, label)
            require(row["state_id"] == "waymo-val-065/"+label+"/"+row["digest"], label)
            require(set(row["views"]) == set(CAMS), label)
            for camera,view in row["views"].items():
                require(len(view["sha256"]) == 6 and
                        all(len(v)==64 for v in view["sha256"].values()), label)
                require(view["exposure_s"] == runs["baseline"][i]["views"][camera]["exposure_s"],
                        label+" exposure")
            if key == "delete_a3":
                require(not row["actors"]["a3"]["active"] and
                        "a3" not in row["metrics"]["actions"] and
                        all(v["pixels"]["a3"] == 0 for v in row["views"].values()) and
                        row["metrics"]["occupied_centres"]+1 == runs["baseline"][i]["metrics"]["occupied_centres"],
                        label+" deletion")
            if i+1 == len(rows):
                require("decision" not in row, label+" terminal")
                continue
            decisions += 1
            next_row = rows[i+1]
            action = row["executed"]
            applied = next_row["metrics"]["actions"]["ego"]
            require(action["steering"] == applied["steer"] == 0. and
                    action["acceleration"] == applied["a"], label+" execution")
            decision = runs["baseline"][i]["decision"] if key=="replay_ego" else row["decision"]
            require(all(action[k]==decision[k] for k in ("acceleration","steering")), label+" command")
            v, a = row["speed_mps"], action["acceleration"]
            dt = min(.1, -v/a) if a < 0 else .1
            expected = v*dt + .5*a*dt**2
            measured = math.dist(row["ego_xyz"][:2], next_row["ego_xyz"][:2])
            max_xy_error = max(max_xy_error, abs(expected-measured))
            require(max_xy_error < 1e-8 and abs(max(0., v+.1*a)-next_row["speed_mps"]) < 1e-9,
                    label+" physical transition")
    for name in ("brake_a9","start_a20","replay_ego","replay_a9","restore"):
        for base,other in zip(runs["baseline"],runs[name]):
            if base["raw"] <= summary["prefix_verified_through_raw"]:
                for field in ("digest","views","metrics","decision"):
                    if field == "decision" and name == "restore" and "decision" not in other:
                        continue
                    require(base[field] == other[field], name+" "+field)
            if name == "replay_ego":
                require(base["ego_xyz"] == other["ego_xyz"], "fixed ego")
            if name == "replay_a9":
                require(base["actors"]["a9"]["xyz"] == other["actors"]["a9"]["xyz"], "fixed a9")
    for condition, control in (("brake_a9","replay_ego"), ("start_a20","replay_a9")):
        actor = "a9" if condition=="brake_a9" else "a20"
        for a, b in zip(runs[condition], runs[control]):
            require(a["actors"][actor]["xyz"] == b["actors"][actor]["xyz"], condition+" intervention")
    return dict(states=frames, decisions=decisions, max_step_error_m=max_xy_error,
                snapshot_triplets=frames+summary["permutation_checks"], verified=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(verify(p.parse_args().folder)))
