"""Remote experiment driver. Save all branch inputs and evidence in a new run directory."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy
from engine import Simulator, configuration
from engine.world import ROOT, digest
from engine.geometry import Road
from .measure import require, measurements, events, audit_trace, audit_pair


def write(path, obj):
    path.write_text(
        json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(out, cfg):
    out.mkdir(parents=True, exist_ok=False)
    write(out / "configuration.json", cfg)
    road = Road()
    trials = {}
    summary = {}
    pairs = {}
    snapshots = {}

    def base(rear, delay):
        w = Simulator(road=road, cfg=cfg, rear=rear, ego_delay=delay)
        tag = ("four" if rear else "three") + "-" + str(delay)
        snap = w.snapshot()
        snapshots[tag] = digest(snap)
        write(out / (tag + ".snapshot.json"), snap)
        return w, snap

    def branch(w, snap, group, letter, d, lock=None, ref=None):
        name = group + "-" + letter + "-" + ("fixed" if lock else str(d))
        job = w.fork(snap).intervene("a20", letter)
        if lock:
            job.lock_reference(lock, trials[ref])
        trial = job.run()
        label = {"R12": "三车", "R17": "四车", "阻断": "阻断"}[group]
        prefix = f"{label} · {cfg['profiles'][letter]['label']}"
        title = prefix + (" · 回放 " + lock if lock else f" · 延迟 {d/10:g} s")
        trial.update(id=name, group=group, label=title, delay=d, reference=ref)
        trials[name] = trial
        residual = audit_trace(trial, cfg)
        stats = measurements(trial)
        count = len(trial["steps"])
        require(trial["contact"] or count == round(cfg["duration"] / cfg["dt"]), "Premature stop")
        if not lock:
            if letter == "A":
                require(
                    all(m["progress_m"] <= 0.01 and m["start_s"] is None for m in stats.values()),
                    "False start",
                )
            if letter in ("B", "C"):
                times = [m["start_s"] for m in stats.values()]
                require(
                    None not in times and all(a < b for a, b in zip(times, times[1:])), "Startup order"
                )
                require(
                    not trial["contact"]
                    and all(
                        m["stop_s"] is not None and m["stop_s"] <= cfg["duration"] - 0.5
                        for m in stats.values()
                    ),
                    "Unsafe or incomplete stop",
                )
        # Time-aligned replay of independently serialized mid-run state in a new simulator.
        mid = min(74, count // 2 if count <= 74 else count - 1)
        restart = w.fork(snap).intervene("a20", letter)
        if lock:
            restart.lock_reference(lock, trials[ref])
        prefix_trace = restart.run(mid * cfg["dt"])
        restored_path = out / (name + ".mid.json")
        write(restored_path, restart.snapshot())
        fresh = Simulator(road=road, cfg=cfg, rear="a0" in trial["actors"])
        replay = fresh.restore(json.loads(restored_path.read_text())).run()
        require(
            replay["frames"] == trial["frames"][mid:]
            and replay["steps"] == trial["steps"][mid:]
            and replay["contact"] == trial["contact"]
            and fresh.snapshot() == job.snapshot(),
            "Restore mismatch",
        )
        require(prefix_trace["frames"] == trial["frames"][: mid + 1], "Prefix mismatch")
        alt = w.fork(snap).intervene("a20", letter)
        if lock:
            alt.lock_reference(lock, trials[ref])
        alt.order.reverse()
        rev = alt.run()
        require(rev["frames"] == trial["frames"] and rev["steps"] == trial["steps"], "Order dependence")
        summary[name] = dict(
            actors=stats,
            contact=trial["contact"],
            steps=count,
            integral_max_error=residual,
            restored_at_step=mid,
            reversed_order_equal=True,
            restore_equal=True,
            final_digest=digest(job.snapshot()),
            reference=ref,
        )
        print(name, count, trial["contact"], flush=True)
        return name

    def add_pair(a, b):
        pairs[b] = dict(reference=a, delta=audit_pair(trials[a], trials[b]))

    # Three-vehicle stage is a hard gate for the rear extension.
    for d in cfg["ego_delays"]:
        w, snap = base(False, d)
        a, b, c, h = [branch(w, snap, "R12", letter, d) for letter in "ABCD"]
        add_pair(a, b)
        add_pair(a, c)
        add_pair(c, h)
    nominal = cfg["policy"]["delay_steps"]
    w, snap = base(False, nominal)
    x, y = [branch(w, snap, "阻断", letter, nominal, "a9", f"R12-C-{nominal}") for letter in "CD"]
    add_pair(x, y)
    require(
        all(
            a["cars"]["ego"] == b["cars"]["ego"]
            for a, b in zip(trials[x]["frames"], trials[y]["frames"])
        )
        and all(
            a["commands"]["ego"] == b["commands"]["ego"]
            for a, b in zip(trials[x]["steps"], trials[y]["steps"])
        )
        and all(trials[q]["contact"] is None for q in (x, y)),
        "Incomplete blocked comparison",
    )
    write(
        out / "R12_pass.json",
        dict(
            verified=True, blocked_ego_equal=True, cases=list(summary), digest=digest([pairs, summary])
        ),
    )
    w, snap = base(True, nominal)
    a, b, c, h = [branch(w, snap, "R17", letter, nominal) for letter in "ABCD"]
    add_pair(a, b)
    add_pair(a, c)
    add_pair(c, h)
    x, y = [branch(w, snap, "R17", letter, nominal, "a0", c) for letter in "CD"]
    add_pair(x, y)
    for tname in (a, b, c, h, x, y):
        tr = trials[tname]
        old = trials[f"R12-{tr['scenario']}-{nominal}"]
        for f, g in zip(tr["frames"], old["frames"]):
            if f["t"] == g["t"]:
                require(
                    all(f["cars"][n] == car for n, car in g["cars"].items()), "Rear affected upstream"
                )
    viewer = []
    for name, trial in trials.items():
        meta = summary[name]
        pair = pairs.get(name, {})
        baseline = None
        if pair:
            origin = trials[pair["reference"]]["scenario"]
            baseline = cfg["profiles"][origin]["label"] + "组"
        trial["events"] = events(trial, meta["actors"], pair.get("delta"), baseline, cfg)
        path = out / (name + ".json")
        write(path, trial)
        meta["sha256"] = sha(path)
        viewer.append({k: v for k, v in trial.items() if k != "steps"})
    write(out / "viewer.json", dict(meta=road.meta, lines=road.lines, cases=viewer))
    sources = {
        str(p.relative_to(ROOT)): sha(p)
        for sub in ("engine", "agents", "evaluation")
        for p in sorted((ROOT / sub).glob("*.py"))
    }
    result = dict(
        schema=1,
        config=cfg,
        python=platform.python_version(),
        numpy=numpy.__version__,
        sources=sources,
        map_sha256=road.meta["tracks_sha256"],
        anchor_gaps=road.meta["anchor_gap_m"],
        snapshots=snapshots,
        cases=summary,
        pairs=pairs,
        blocked_equal=True,
        rear_upstream_equal=True,
        viewer_sha256=sha(out / "viewer.json"),
        r12_gate_sha256=sha(out / "R12_pass.json"),
        states=sum(len(t["frames"]) for t in trials.values()),
        transitions=sum(len(t["steps"]) for t in trials.values()),
    )
    write(out / "summary.json", result)
    print("VERIFIED", len(trials), result["states"], sha(out / "summary.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=Path)
    args = p.parse_args()
    run(args.out, configuration(args.config))
