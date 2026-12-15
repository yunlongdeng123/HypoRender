"""One-factor rear-clearance sweep, with policy and observation delay crossed."""
from pathlib import Path
import argparse
from engine import config, Simulator
from engine.road import Road, ROOT
from .run import save, first, digest


def scan(cfg):
    r = Road()
    gaps = sorted({k / 4 for k in range(4, 27)} | {2.20, 2.24, 2.26, 2.30, 4.42, 4.43})
    rows = []
    for gap in gaps:
        base = Simulator(r, cfg, dict(rear_gap=gap))
        for delay in (0, 3, 6):
            pair = []
            for weight in (cfg["cooperation"], 0.0):
                w = base.fork().intervene(observation_steps=delay, cooperation=weight)
                data = w.run()
                fs = data["frames"]
                assert data["contact"] is None and data["outcome"] in ("完成", "放弃")
                pair.append(
                    dict(
                        accepted=w.merge_t,
                        brake=first(data["steps"], lambda s: s["actions"]["ego"]["accel"] < 0),
                        min_speed=round(min(f["cars"]["ego"]["vx"] for f in fs), 6),
                        rear_at_deadline=round(
                            fs[round((cfg["request_at"] + cfg["wait"]) / cfg["dt"])]["rear"], 6
                        ),
                    )
                )
            rows.append(
                dict(gap=gap, delay=round(delay * cfg["dt"], 2), cooperative=pair[0], keep=pair[1])
            )
    tally = {}
    for dt in sorted({x["delay"] for x in rows}):
        t = {"both": [], "cooperative_only": [], "neither": [], "keep_only": []}
        for row in rows:
            if row["delay"] != dt:
                continue
            a, b = (row[k]["accepted"] is not None for k in ("cooperative", "keep"))
            key = ("both" if b else "cooperative_only") if a else ("keep_only" if b else "neither")
            t[key].append(row["gap"])
        tally[str(dt)] = t
    return dict(tested_gaps=gaps, trials=len(rows) * 2, tally=tally, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=Path, default=ROOT / "scenarios/r15.json")
    args = p.parse_args()
    result = scan(config(args.config))
    result["config_sha256"] = digest(args.config)
    save(args.out / "sensitivity.json", result, True)
    print(result["trials"], result["tally"])
