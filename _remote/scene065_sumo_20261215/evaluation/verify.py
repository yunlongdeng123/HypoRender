"""Verify interventions, counterfactual ordering and cross-process prefix replay."""
import json, math, tempfile, argparse
from pathlib import Path
from itertools import combinations
from engine.world import World, Scene, api
from engine.contact import sweep
from .run import sha, save


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def read(path):
    return json.loads(path.read_text())


def verify(out):
    summary = read(out / "summary.json")
    native = read(out / "fcd_audit.json")
    require(native["passed"] and native["summary_sha256"] == sha(out / "summary.json"), "FCD binding")
    require(
        native["network_sha256"] == summary["network_sha256"] == sha(out / "road.net.xml"),
        "network binding",
    )
    sc = Scene()
    cases = {}
    intervals = 0
    pair_checks = 0
    states = 0
    max_grid_error = 0.0
    max_lat_error = 0.0
    for name, m in summary["cases"].items():
        path = out / (name + ".json")
        require(sha(path) == m["sha256"], name)
        d = read(path)
        cases[name] = d
        c = d["config"]
        fs = d["frames"]
        steps = d["steps"]
        require(
            m["contact"] is None and len(fs) == 1 + len(steps) == 1 + round(c["duration"] / c["dt"]),
            name + " early exit",
        )
        require(c["seed"] == 17 and c["dt"] == 0.1, "clock")
        states += len(fs)
        for n, b in fs[0]["cars"].items():
            if c["layout"] == "observed":
                src = sc.raw[c["raw"]][n]
                max_grid_error = max(max_grid_error, abs(src["x"] - b["x"]))
                max_lat_error = max(max_lat_error, abs(src["y"] - b["y"]))
        for k, (f, s, q) in enumerate(zip(fs, steps, fs[1:])):
            cmd = s["commands"]
            intervals += 1
            require(set(cmd) <= set(("ego", "a20", "a3")) and s["t"] == f["t"], name + " commands")
            require((c["ego"] == "native") == ("ego" not in cmd), name + " driver")
            require(not s["native_colliding"], name + " collision")
            require(
                sweep(f["cars"], q["cars"], 0.1) is None and sc.road.edges.clear(f["cars"], q["cars"]),
                name + " sweep",
            )
            pair_checks += len(list(combinations(d["actors"], 2)))
            if "a3" in cmd:
                require(cmd["a3"].keys() <= {"target_lane", "window", "signal"}, "external steering")
            if "a20" in cmd:
                require(
                    "profile" in c and abs(cmd["a20"]["speed"] - q["cars"]["a20"]["v"]) < 1.0e-8,
                    "pickup",
                )
            o = s["observation"]
            e = f["cars"]["ego"]
            require(
                o["lead"] == e["lead"] and o["velocity"] == e["v"] and o["gap"] == e["gap"], "ego input"
            )
            lag = k - c.get("delay", 0)
            require(o["observed_t"] == (fs[lag]["t"] if lag >= 0 else None), "signal clock")
            require(
                o["indicator"] == bool(lag >= 0 and fs[lag]["signal"] and c["ego"] != "mask"),
                "signal mask",
            )
            for n, b in q["cars"].items():
                require(b["lane"] == sc.road.lane(b["x"], b["y"]), name + " Waymo lane")
        if c.get("request") is not None:
            req = [s["t"] for s in steps if "target_lane" in s["commands"].get("a3", {})]
            require(req == [c["request"]], name + " lane request count")
    require(states == native["frames"] and max_grid_error < 0.001 and max_lat_error < 0.25, "snapping")
    require(max(b["s"] for f in cases["still"]["frames"] for b in f["cars"].values()) <= 0.01, "drift")
    for a, b in [("normal", "three_c"), ("hard", "three_d")]:
        for l, r in zip(cases[a]["frames"], cases[b]["frames"]):
            require(all(l["cars"][n] == z for n, z in r["cars"].items()), "upstream invariance")

    def prefix(a, b, k):
        l, r = cases[a], cases[b]
        require(
            l["frames"][: k + 1] == r["frames"][: k + 1] and l["steps"][:k] == r["steps"][:k],
            a + " common prefix",
        )

    prefix("hard", "normal", 70)
    prefix("three_d", "three_c", 70)
    prefix("cut_brake", "yield", 80)
    prefix("hold_brake", "hold", 80)
    for name in ("yield", "native", "wide", "r15_yield", "early", "late", "cut_brake"):
        m = summary["cases"][name]
        clocks = [
            m[key] for key in ("lateral_s", "sumo_switch_s", "center_s", "footprint_s", "aligned_s")
        ]
        require(all(t is not None for t in clocks) and clocks == sorted(clocks), name + " merge")
        require(m["lead_switch_s"] == m["sumo_switch_s"] and m["outcome"] == "已居中", name + " lead")
    for name in ("hold", "mask", "silent", "five_raw", "r15_keep", "hold_brake"):
        require(
            all(f["cars"]["a3"]["sumo_lane"] == "waymo_0" for f in cases[name]["frames"]),
            name + " blocked",
        )
    for l, r in zip(cases["hold"]["frames"], cases["mask"]["frames"]):
        require(l["cars"] == r["cars"], "mask effect")
    a, b = cases["yield"], cases["hold"]
    require(
        all(x["cars"] == y["cars"] for x, y in zip(a["frames"][:15], b["frames"][:15])),
        "initial paired physics",
    )
    require(
        [s["commands"].get("a3", {}) for s in a["steps"]]
        == [s["commands"].get("a3", {}) for s in b["steps"]],
        "paired signal writes",
    )
    require(a["config"]["ego"] != b["config"]["ego"] and a["initial"] == b["initial"], "paired ego")
    causal = {}
    for left, right, actors in [
        ("cut_brake", "yield", ["a20", "a9", "a3", "ego", "a0"]),
        ("hold_brake", "hold", ["a20", "a9", "ego", "a0"]),
        ("hard", "normal", ["a20", "a9", "ego", "a0"]),
    ]:
        times = {}
        for n in actors:
            t = next(
                l["t"]
                for l, r in zip(cases[left]["frames"], cases[right]["frames"])
                if abs(l["cars"][n]["v"] - r["cars"][n]["v"]) > 1.0e-6
            )
            require(t == summary["pairs"][left + "__" + right][n]["v"]["first"], "timing")
            times[n] = t
        require(list(times.values()) == sorted(set(times.values())), "propagation")
        causal[left + "__" + right] = times
    require(summary["pairs"]["hold_brake__hold"]["a3"]["v"]["peak"] == 0, "adjacent lane")
    for n in ["a20", "a9"]:
        require(summary["pairs"]["yield__hold"][n]["v"]["peak"] == 0, "upstream")
    checks = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        sc.network(tmp)
        require(sha(tmp / "road.net.xml") == summary["network_sha256"], "map recompile")
        for snap in read(out / "prefix.json"):
            for name in ["yield", "cut_brake"] if snap["k"] == 80 else ["yield"]:
                record = cases[name]
                with World(sc, record["config"], tmp) as w:
                    replay = w.restore(snap).run()
                require(
                    replay["frames"] == record["frames"] and replay["steps"] == record["steps"],
                    name + " cold replay",
                )
                checks.append(dict(case=name, prefix=snap["k"], steps=len(replay["steps"]) - snap["k"]))
    result = dict(
        run=out.name,
        passed=True,
        backend=api.getVersion()[1],
        cases=len(cases),
        states=states,
        intervals=intervals,
        swept_pairs=pair_checks,
        contacts=0,
        max_snap_x_m=max_grid_error,
        max_snap_y_m=max_lat_error,
        first_velocity_difference_s=causal,
        replays=checks,
        summary_sha256=sha(out / "summary.json"),
        native_sha256=sha(out / "fcd_audit.json"),
    )
    save(out / "audit.json", result, True)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    verify(p.parse_args().out)
