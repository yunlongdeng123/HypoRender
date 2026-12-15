"""Produce paired SUMO scenarios and a portable BEV data projection."""
from pathlib import Path
import argparse, hashlib, json, math
from engine.world import Scene, World, api, config, expand


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, x, pretty=False):
    p.write_text(
        json.dumps(
            x,
            indent=2 if pretty else None,
            allow_nan=False,
            ensure_ascii=False,
            separators=None if pretty else (",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    return sha(p)


def first(fs, fn):
    return next((f["t"] for f in fs if fn(f)), None)


def fully_in(road, b):
    rot = complex(math.cos(b["yaw"]), math.sin(b["yaw"]))
    pts = [
        complex(b["x"], b["y"]) + complex(i * b["length"] / 2, j * b["width"] / 2) * rot
        for i in (-1, 1)
        for j in (-1, 1)
    ]
    return all(road.lane(q.real, q.imag) in (182, 135) for q in pts)


def measure(d, sc):
    c = d["config"]
    fs = d["frames"]
    ss = d["steps"]
    events = []

    def add(t, n, k, detail):
        if t is not None:
            events.append(dict(t=t, actor=n, kind=k, detail=detail))

    m = dict(states=len(fs), intervals=len(ss), contact=d["contact"], cars={})
    for t, a in c.get("commands", []):
        if t <= fs[-1]["t"]:
            add(t, "a20", "制动指令" if a < 0 else "起步指令" if a > 0 else "匀速指令", f"{a:+.2f} m/s²")
    if c.get("request") is not None:
        add(c["request"], "a3", "申请并线", "向左 · 等待上限 %.1f s" % c["window"])
    for n in d["actors"]:
        rows = [f["cars"][n] for f in fs]
        valid = [b["gap"] for b in rows if b["gap"] is not None]
        start = first(fs, lambda f: f["cars"][n]["v"] > 0.01)
        brake = first(fs, lambda f: f["cars"][n]["a"] < -0.01)
        if start and start > 0:
            add(start, n, "开始行驶", "车速超过 0.01 m/s")
        add(brake, n, "首次减速", "实测纵向加速度小于 −0.01 m/s²")
        stop = first(fs, lambda f: start is not None and f["t"] > start and f["cars"][n]["v"] <= 0.01)
        add(stop, n, "停车", "车速回落至 0.01 m/s 以内")
        m["cars"][n] = dict(
            start_s=start,
            brake_s=brake,
            stop_s=stop,
            travel_m=rows[-1]["s"],
            min_gap_m=min(valid, default=None),
            min_v=min(b["v"] for b in rows),
            min_a=min(b["a"] for b in rows),
            end_v=rows[-1]["v"],
            max_lat_mps=max(abs(b["vLat"]) for b in rows),
        )
    m["first_yield_command_s"] = first(ss, lambda s: s["ego_mode"] == "减速让行")
    m["first_recover_command_s"] = first(ss, lambda s: s["ego_mode"] == "恢复车速")
    m["first_follow_command_s"] = first(ss, lambda s: s["ego_mode"] == "跟车减速")
    add(m["first_yield_command_s"], "ego", "让行指令", "外部控制器请求减速")
    add(m["first_recover_command_s"], "ego", "恢复指令", "依据观测恢复巡航")
    add(m["first_follow_command_s"], "ego", "跟驰指令", "根据直接前车的车距和相对速度减速")
    m["ego_speed_clips"] = sum(
        1
        for s, f in zip(ss, fs[1:])
        if "ego" in s["commands"] and f["cars"]["ego"]["v"] < s["commands"]["ego"]["speed"] - 1.0e-6
    )
    if "a3" in d["actors"]:
        m.update(
            indicator_s=first(fs, lambda f: f["signal"]),
            lateral_s=first(fs, lambda f: abs(f["cars"]["a3"]["vLat"]) > 1e-6),
            sumo_switch_s=first(fs, lambda f: f["cars"]["a3"]["sumo_lane"] == "waymo_1"),
            lead_switch_s=first(fs, lambda f: f["cars"]["ego"]["lead"] == "a3"),
            center_s=first(fs, lambda f: f["cars"]["a3"]["lane"] in (182, 135)),
            footprint_s=first(fs, lambda f: fully_in(sc.road, f["cars"]["a3"])),
            aligned_s=first(fs, lambda f: f["phase"] == "已居中"),
            initial_rear_m=fs[0]["rear"],
            initial_front_m=fs[0]["front"],
            end_yaw_deg=math.degrees(fs[-1]["cars"]["a3"]["yaw"]),
        )
        add(m["indicator_s"], "a3", "转向灯亮", "首次可观测")
        add(m["lateral_s"], "a3", "开始横移", "SUMO 首次输出横向速度")
        add(m["sumo_switch_s"], "a3", "车道切换", "SUMO 车道索引 0 → 1")
        add(m["lead_switch_s"], "ego", "前车切换", "a9 → a3")
        add(m["center_s"], "a3", "中心越线", "车身中心越过实测虚线")
        add(m["footprint_s"], "a3", "整车越线", "四角均进入目标车道")
        add(m["aligned_s"], "a3", "车道居中", "横向偏差 < 1 cm · 横向速度 < 0.01 m/s")
        if fs[-1]["phase"] == "请求到期":
            add(round(c["request"] + c["window"], 6), "a3", "请求到期", "未换道，留在原车道")
        outcome = fs[-1]["phase"]
    else:
        outcome = fs[-1]["phase"]
    if d["contact"]:
        outcome = "首次接触"
        add(d["contact"]["t"], d["contact"]["pair"][0], outcome, " / ".join(d["contact"]["pair"]))
    d.update(
        events=sorted(events, key=lambda e: e["t"]),
        outcome=outcome,
        id=c["id"],
        label=c["label"],
        group=c["group"],
    )
    m["outcome"] = outcome
    return m


def compare(a, b):
    effects = {}
    for n in a["actors"]:
        if n not in b["actors"]:
            continue
        delta = {}
        for field in ("x", "s", "v", "a", "vLat", "y"):
            pairs = [
                (l["t"], abs(l["cars"][n][field] - r["cars"][n][field]))
                for l, r in zip(a["frames"], b["frames"])
                if l["t"] == r["t"]
            ]
            delta[field] = dict(
                first=next((t for t, v in pairs if v > 1e-6), None), peak=max(v for t, v in pairs)
            )
        effects[n] = delta
    return effects


def generate(out, source):
    p = config(source)
    sc = Scene()
    out.mkdir(parents=True, exist_ok=False)
    sc.network(out)
    meta = dict(
        scene=p["scene"],
        dt=p["dt"],
        seed=p["seed"],
        sumo=api.getVersion()[1],
        raw=sc.raw,
        map_sha256=sc.road.meta["map_sha256"],
        names_sha256=sc.road.meta["names_sha256"],
        origin=sc.road.meta["origin"],
        rotation_rad=sc.road.meta["rotation_rad"],
    )
    summary = dict(
        meta=meta,
        network_sha256=sha(out / "road.net.xml"),
        source_sha256=sha(source),
        cases={},
        pairs={},
    )
    save(out / "config.json", p, True)
    viewer = dict(meta=meta, lines=sc.road.lines, cases=[], presets=p["presets"])
    records = {}
    for item in p["cases"]:
        c = expand(p, item)
        name = c["id"]
        with World(sc, c, out) as sim:
            if name == "yield" and c["duration"] >= 8.0:
                snapshots = []
                for k in (10, 25, 39, 53, 80):
                    while len(sim.steps) < k:
                        sim.step()
                    snapshots.append(sim.snapshot())
                save(out / "prefix.json", snapshots, True)
            trial = sim.run()
        metric = measure(trial, sc)
        summary["cases"][name] = metric
        records[name] = trial
        print(
            name,
            trial["outcome"],
            metric.get("lateral_s"),
            metric.get("center_s"),
            metric.get("aligned_s"),
            metric["ego_speed_clips"],
            flush=True,
        )
    for a, b in [
        ("yield", "hold"),
        ("native", "yield"),
        ("yield", "mask"),
        ("cut_brake", "yield"),
        ("hold_brake", "hold"),
        ("hard", "normal"),
        ("three_d", "three_c"),
        ("early", "late"),
        ("r15_yield", "r15_keep"),
    ]:
        if not {a, b} <= records.keys():
            continue
        e = compare(records[a], records[b])
        summary["pairs"][a + "__" + b] = e
        if a in ("hard", "three_d", "cut_brake", "hold_brake"):
            for n, details in e.items():
                t = details["v"]["first"]
                if t is not None:
                    records[a]["events"].append(
                        dict(t=t, actor=n, kind="速度分化", detail="相对「" + records[b]["label"] + "」")
                    )
    for name, d in records.items():
        d["events"].sort(key=lambda x: x["t"])
        summary["cases"][name]["sha256"] = save(out / (name + ".json"), d)
        viewer["cases"].append(
            {k: v for k, v in d.items() if k not in ("config", "steps", "initial", "native_endpoint")}
        )
    summary["viewer_sha256"] = save(out / "viewer.json", viewer)
    save(out / "summary.json", summary, True)
    print("states", sum(m["states"] for m in summary["cases"].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path, default=Path("scenarios/sumo.json"))
    args = parser.parse_args()
    generate(args.out, args.config)
