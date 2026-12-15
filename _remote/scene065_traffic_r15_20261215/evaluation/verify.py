"""Independently reconstruct kinematics, directed edges, policy evidence and resume traces."""
import json, math, argparse
from pathlib import Path
from engine import Simulator, config
from engine.road import Road, interpolate
from .run import save, digest


def require(value, text):
    if not value:
        raise ValueError(text)


def close(x, y):
    require(abs(x - y) < 1e-8, (x, y))


def read(path):
    return json.loads(path.read_text())


def extents(b):
    z = complex(b["x"], b["y"])
    rotation = complex(math.cos(b["yaw"]), math.sin(b["yaw"]))
    vertices = [
        z + rotation * complex(i * b["length"] / 2, j * b["width"] / 2)
        for i in (-1, 1)
        for j in (-1, 1)
    ]
    return min(z.real for z in vertices), max(z.real for z in vertices), vertices


def verify(out):
    summary = read(out / "summary.json")
    require(digest(out / "config.json") == summary["saved_config_sha256"], "config")
    cfg = config(out / "config.json")
    r = Road()
    dt = cfg["dt"]
    cases = {}
    report = {}
    count_steps = count_options = count_gaps = 0
    for name, info in summary["cases"].items():
        path = out / (name + ".json")
        require(digest(path) == info["sha256"], name)
        trial = read(path)
        cases[name] = trial
        plan = trial["plan"]
        steps = trial["steps"]
        frames = trial["frames"]
        require(
            trial["contact"] is None
            and len(frames) == len(steps) + 1
            and len(steps) == round(cfg["duration"] / dt),
            name,
        )
        require(frames[-1]["decision"] is None and frames[-1]["phase"] != "并线中", name)
        min_front = min_rear = 1e6
        all_in = None
        crossing = None
        first_enter = None
        min_outside = 1e6
        last = False
        for i, f in enumerate(frames):
            close(f["t"], i * dt)
            cars = f["cars"]
            a = cars["a3"]
            e = cars["ego"]
            lead = cars["a9"]
            require(set(cars) == {"a3", "a9", "ego"}, name)
            for b in cars.values():
                close(b["v"], math.hypot(b["vx"], b["vy"]))
                close(b["yaw"], math.atan2(b["vy"], b["vx"]))
            F = extents(lead)[0] - extents(a)[1]
            B = extents(a)[0] - extents(e)[1]
            close(f["front"], F)
            close(f["rear"], B)
            require(min(F, B) > 0, name + " box projection")
            side = r.signed_distance(a["x"], a["y"]) > 0
            require((a["lane"] == 182) == side and (not last or side), name + " lane transition")
            last = side
            if side and crossing is None:
                crossing = f["t"]
            if trial["merge_t"] is not None and trial["merge_t"] <= f["t"] <= info["settled_s"]:
                min_front = min(min_front, F)
                min_rear = min(min_rear, B)
                corners = extents(a)[2]
                margins = [r.signed_distance(z.real, z.imag) for z in corners]
                if max(margins) > 0 and first_enter is None:
                    first_enter = f["t"]
                if min(margins) > 0 and all_in is None:
                    all_in = f["t"]
                for z in corners:
                    min_outside = min(
                        min_outside,
                        interpolate(r.xy["34"], z.real) - z.imag,
                        z.imag - interpolate(r.xy["35"], z.real),
                    )
                q = max(0, min(1, (f["t"] - trial["merge_t"]) / cfg["lateral_duration"]))
                close(a["y"], r.target * (10 * q ** 3 - 15 * q ** 4 + 6 * q ** 5))
            if i == len(steps):
                break
            s = steps[i]
            count_steps += 1
            close(s["t"], f["t"])
            close(s["dt"], dt)
            m = s["actions"]["a3"]
            g = s["actions"]["ego"]
            require(f["decision"] == {"ego": g, "a3": m}, name + " outgoing action")
            for n, b in cars.items():
                nxt = frames[i + 1]["cars"][n]
                acc = g["accel"] if n == "ego" else 0.0
                close(nxt["vx"], max(b["vx"] + acc * dt, 0))
                close(nxt["x"], b["x"] + (nxt["vx"] + b["vx"]) * dt / 2)
                close(nxt["a"], (nxt["v"] - b["v"]) / dt)
            lag = i - plan["observation_steps"]
            o = s["observed"]
            require((o is None) == (lag < 0), name + " delay")
            if o is not None:
                source = frames[lag]
                require(
                    o["t"] == source["t"] and o["signal"] == (source["signal"] and not plan["mask"]),
                    name + " signal",
                )
                require(
                    set(o) == {"t", "signal", "objects"} and set(o["objects"]) == {"a3", "a9"},
                    name + " visibility",
                )
                for n, b in o["objects"].items():
                    require(
                        set(b) == {"x", "y", "vx", "length", "width", "yaw"}
                        and all(source["cars"][n][k] == v for k, v in b.items()),
                        name + " observation",
                    )
            if m["test"] is not None:
                count_gaps += 1
                test = m["test"]
                T = cfg["lateral_duration"]
                threshold = (
                    cfg["base_clearance"]
                    + cfg["headway"] * a["vx"]
                    + 0.5 * (math.hypot(a["length"], a["width"]) - a["length"])
                )
                fl = min(F, F + T * (lead["vx"] - a["vx"]))
                bl = min(B, B + T * (a["vx"] - e["vx"]))
                close(test["front_lower"], fl)
                close(test["rear_lower"], bl)
                close(test["threshold"], threshold)
                accept = min(fl, bl) >= threshold
                expiry = round((cfg["request_at"] + cfg["wait"]) / dt)
                require(
                    test["accept"] == accept
                    and m["phase"] == ("并线中" if accept else "放弃" if i >= expiry else "等待"),
                    name + " gap",
                )
            if g["options"]:
                require(
                    o and o["signal"] and len(g["options"]) == len(cfg["decelerations"]),
                    name + " preview",
                )
                for x in g["options"]:
                    count_options += 1
                    h = g["preview"]
                    brake = -x["accel"]
                    stop = min(h, e["vx"] / brake) if brake else h
                    loss = e["vx"] * (h - stop) + 0.5 * brake * stop ** 2
                    close(x["travel_cost"], loss)
                    close(
                        x["utility"],
                        plan["cooperation"] * int(x["reply"]["accept"])
                        - loss
                        - 0.15 * brake ** 2
                        - 0.05 * (brake + e["ax"]) ** 2,
                    )
                best = max((x["utility"], x["accel"]) for x in g["options"])[1]
                close(g.get("proposed", g["accel"]), best)
        require(
            info["cross_center_s"] == crossing and info["whole_box_s"] == all_in, name + " crossing"
        )
        if trial["merge_t"] is not None:
            require(
                first_enter < crossing < all_in <= info["settled_s"] and min_outside > 0,
                name + " corridor",
            )
            close(min_front, info["merge_front_m"])
            close(min_rear, info["merge_rear_m"])
            close(frames[-1]["cars"]["a3"]["yaw"], 0.0)
            report[name] = dict(
                first_corner_s=first_enter,
                center_s=crossing,
                all_corners_s=all_in,
                settled_s=info["settled_s"],
                min_outer_line_margin_m=min_outside,
                min_front_m=min_front,
                min_rear_m=min_rear,
            )
    y = cases["yield"]
    k = cases["keep"]
    v = cases["veto"]

    def first_difference(a, b, field, fn):
        return next((x["t"] for x, z in zip(a[field], b[field]) if fn(x) != fn(z)), None)

    edges = dict(
        first_ego_input_s=first_difference(y, cases["mask"], "steps", lambda x: x["observed"]),
        first_ego_command_s=first_difference(y, k, "steps", lambda x: x["actions"]["ego"]["accel"]),
        first_ego_position_s=first_difference(y, k, "frames", lambda x: x["cars"]["ego"]["x"]),
        first_a3_choice_s=first_difference(y, k, "steps", lambda x: x["actions"]["a3"]["phase"]),
        first_a3_lateral_s=first_difference(y, k, "frames", lambda x: x["cars"]["a3"]["y"]),
        first_ego_recovery_command_vs_veto_s=first_difference(
            y, v, "steps", lambda x: x["actions"]["ego"]["accel"]
        ),
        first_ego_position_vs_veto_s=first_difference(y, v, "frames", lambda x: x["cars"]["ego"]["x"]),
    )
    require(
        y["key"] == k["key"] == v["key"]
        and [f["signal"] for f in y["frames"]] == [f["signal"] for f in v["frames"]],
        "paired replay",
    )
    require(
        all(t is not None for t in edges.values()) and list(edges.values()) == sorted(edges.values()),
        "causal ordering",
    )
    for case in ("keep", "mask", "freeze", "tight", "tight_keep", "rolling"):
        require(cases[case]["outcome"] == "放弃", case)
    for case in ("yield", "open", "open_keep", "d0", "d6", "anchor"):
        require(cases[case]["outcome"] == "完成", case)
    resumes = {}
    for p in sorted(out.glob("state_*.json")):
        snap = read(p)
        n = snap["k"]
        res = Simulator(r, cfg).restore(snap).run()
        require(
            res["steps"] == y["steps"][n:]
            and res["frames"]
            == [{k: v for k, v in f.items() if k != "decision"} for f in y["frames"][n:]],
            "restore",
        )
        resumes[str(n)] = dict(verified_steps=len(res["steps"]), sha256=digest(p))
    require(len(resumes) == 3, "restores")
    scan = read(out / "sensitivity.json")
    require(
        scan["config_sha256"] == summary["config_sha256"]
        and scan["trials"] == 2 * len(scan["rows"]) == 174,
        "scan",
    )
    require(len({(x["gap"], x["delay"]) for x in scan["rows"]}) == 87, "sweep grid")
    for item in scan["rows"]:
        which = next(k for k, v in scan["tally"][str(item["delay"])].items() if item["gap"] in v)
        require(
            (item["cooperative"]["accepted"] is not None) == (which in ("both", "cooperative_only")),
            "yield scan",
        )
        require((item["keep"]["accepted"] is not None) == (which in ("both", "keep_only")), "keep scan")
        if item["gap"] == cfg["rear_gap"]:
            name = {0.0: "d0", 0.3: "yield", 0.6: "d6"}[item["delay"]]
            for key, c in [("cooperative", name), ("keep", "keep")]:
                require(item[key]["accepted"] == cases[c]["merge_t"], "nominal vs scan")
                close(item[key]["min_speed"], summary["cases"][c]["min_ego_speed_mps"])
    a = dict(
        passed=True,
        run=out.name,
        experiments=len(cases),
        states=count_steps + len(cases),
        steps=count_steps,
        actor_pairs_per_interval=3,
        gap_tests=count_gaps,
        candidate_utilities=count_options,
        contacts=0,
        causal_order=edges,
        completed_merges=report,
        restarts=resumes,
        summary_sha256=digest(out / "summary.json"),
        sensitivity_sha256=digest(out / "sensitivity.json"),
    )
    save(out / "audit.json", a, True)
    print(json.dumps(a, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    verify(parser.parse_args().out)
