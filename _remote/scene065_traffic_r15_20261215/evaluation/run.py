"""Generate a deterministic batch, keeping complete policy traces separate from the replay."""
from pathlib import Path
from math import cos, sin, degrees
import argparse, hashlib, json
from engine import Simulator, config, compare
from engine.road import Road, ROOT


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, x, pretty=False):
    p.write_text(
        json.dumps(
            x,
            allow_nan=False,
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
        + "\n",
        encoding="utf8",
    )
    return digest(p)


def first(rows, cond):
    return next((x["t"] for x in rows if cond(x)), None)


def events(run, p):
    rows = []

    def add(t, actor, kind, detail):
        if t is not None:
            rows.append(dict(t=t, actor=actor, kind=kind, detail=detail))

    steps = run["steps"]
    fs = run["frames"]
    plan = run["plan"]
    if plan["request"]:
        add(p["request_at"], "a3", "请求", "尝试进入左侧目标车道")
    else:
        add(p["request_at"], "a3", "无请求", "对照组维持原车道")
    add(first(fs, lambda f: f["signal"]), "a3", "转向灯", "首次可观测")
    prev = "直行"
    last = None
    for s in steps:
        a, e = s["actions"]["a3"], s["actions"]["ego"]
        test = a["test"]
        t = s["t"]
        if a["phase"] != prev and a["phase"] != "完成":
            detail = (
                "仅重放转向灯"
                if not test
                else "前 %.2f m · 后 %.2f m · 要求 ≥ %.2f m"
                % (test["front_lower"], test["rear_lower"], test["threshold"])
            )
            add(t, "a3", {"并线中": "接受并线"}.get(a["phase"], a["phase"]), detail)
            prev = a["phase"]
        if e["reason"] == "predict" and last is None:
            add(t, "ego", "首次评估", "观测到转向灯，评估四种动作")
            last = "保持"
        if last is not None and last != e["mode"]:
            add(t, "ego", e["mode"], "纵向指令 %+.2f m/s²" % (e["accel"] + 0.0))
            last = e["mode"]
    if plan["mask"]:
        add(p["request_at"], "ego", "屏蔽信号", "保留车辆位置与物理占用")
    add(first(fs, lambda f: f["progress"] > 0), "a3", "横移", "首次出现横向位移")
    add(first(fs, lambda f: f["cars"]["a3"]["lane"] == 182), "a3", "越线", "车身中心进入车道 182")
    add(first(fs, lambda f: f["phase"] == "完成"), "a3", "回正", "横向速度和相对航向归零")
    if run["contact"]:
        add(run["contact"]["t"], "a3", "接触", "首次车身接触，停止推演")
    return sorted(rows, key=lambda e: e["t"])


def simulate(r, cfg, snapshots=None):
    signal = None
    anchors = {}
    for case in cfg["cases"]:
        init = {k: case[k] for k in ("front_gap", "rear_gap") if k in case}
        key = tuple(sorted(init.items()))
        if key not in anchors:
            anchors[key] = Simulator(road=r, cfg=cfg, initial=init)
        w = anchors[key].fork()
        w.intervene(
            **{k: v for k, v in case.items() if k in w.plan},
            ref_signal=signal if case.get("lock") == "a3" else None
        )
        if snapshots and case["id"] == "yield":
            replay = w.fork()
            for k in (16, 34, 52):
                replay.run((k - replay.k) * w.dt)
                save(snapshots / ("state_%02d.json" % k), replay.snapshot())
        trial = w.run()
        for f, row in zip(trial["frames"], trial["steps"]):
            f["decision"] = {n: row["actions"][n] for n in ("a3", "ego")}
        trial["frames"][-1]["decision"] = None
        trial.update(
            id=case["id"],
            label=case["label"],
            group=case["group"],
            plan=w.plan,
            key=w.key,
            merge_t=w.merge_t,
        )
        if case["id"] == "yield":
            signal = [f["signal"] for f in trial["frames"]]
        trial["events"] = events(trial, cfg)
        yield trial


def corners(b):
    for dx in (-b["length"] / 2, b["length"] / 2):
        for dy in (-b["width"] / 2, b["width"] / 2):
            yield (
                b["x"] + dx * cos(b["yaw"]) - dy * sin(b["yaw"]),
                b["y"] + dx * sin(b["yaw"]) + dy * cos(b["yaw"]),
            )


def metrics(run, r):
    fs = run["frames"]
    ss = run["steps"]
    go = run["merge_t"]
    active = [f for f in fs if go is not None and f["t"] >= go and f["progress"] < 1]

    def minval(a, k):
        return min((f[k] for f in a), default=None)

    def whole(f):
        return f["progress"] > 0 and all(r.lane(x, y) == 182 for x, y in corners(f["cars"]["a3"]))

    return dict(
        outcome=run["outcome"],
        states=len(fs),
        steps=len(ss),
        contact=run["contact"],
        initial_front_m=fs[0]["front"],
        initial_rear_m=fs[0]["rear"],
        min_front_m=minval(fs, "front"),
        min_rear_m=minval(fs, "rear"),
        first_ego_brake_s=first(ss, lambda s: s["actions"]["ego"]["accel"] < 0),
        first_ego_recover_s=first(ss, lambda s: s["actions"]["ego"]["accel"] > 1e-6),
        accepted_s=go,
        cancel_s=first(ss, lambda s: s["actions"]["a3"]["phase"] == "放弃"),
        cross_center_s=first(fs, lambda f: f["cars"]["a3"]["lane"] == 182),
        whole_box_s=first(fs, whole),
        settled_s=first(fs, lambda f: f["phase"] == "完成"),
        merge_front_m=minval(active, "front"),
        merge_rear_m=minval(active, "rear"),
        min_ego_speed_mps=min(f["cars"]["ego"]["v"] for f in fs),
        ego_travel_m=fs[-1]["cars"]["ego"]["s"],
        peak_lateral_accel_mps2=max(abs(f["cars"]["a3"]["ay"]) for f in fs),
        peak_yaw_deg=max(abs(degrees(f["cars"]["a3"]["yaw"])) for f in fs),
        rear_at_4s_m=next((f["rear"] for f in fs if f["t"] == 4.0), None),
    )


def generate(out, configuration):
    cfg = config(configuration)
    r = Road()
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    viewer = dict(meta=r.meta, lines=r.lines, cases=[])
    summary = dict(config_sha256=digest(configuration), meta=r.meta, cases={})
    save(out / "config.json", cfg, True)
    for trial in simulate(r, cfg, out):
        name = trial["id"]
        assert name.isidentifier() and name not in results
        results[name] = trial
        m = metrics(trial, r)
        m["sha256"] = save(out / (name + ".json"), trial)
        summary["cases"][name] = m
        viewer["cases"].append({k: v for k, v in trial.items() if k != "steps"})
        print(
            name,
            m["outcome"],
            m["first_ego_brake_s"],
            m["accepted_s"],
            m["cross_center_s"],
            m["settled_s"],
        )
    summary["saved_config_sha256"] = digest(out / "config.json")
    summary["viewer_sha256"] = save(out / "viewer.json", viewer)
    summary["diff_vs_yield"] = {
        k: compare(results["yield"], v)
        for k, v in results.items()
        if k in ("keep", "veto", "mask", "freeze", "rolling")
    }
    save(out / "summary.json", summary, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "scenarios/r15.json")
    args = parser.parse_args()
    generate(args.out, args.config)
