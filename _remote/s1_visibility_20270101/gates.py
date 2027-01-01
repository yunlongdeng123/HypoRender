"""Paired, equal-vehicle screen for a small follow-up validation only.

All deltas are candidate minus baseline, including lower-is-better metrics.
Missing values never enter means, counts of wins, or bootstrap samples.
Run `python -B gates.py` to check the contract.
"""
import json
import math
import random


METRICS = ("core", "rim", "full", "exterior", "ray", "blocked", "arrive", "old")
LOWER = frozenset(("exterior", "ray", "blocked", "old"))
REQUIRED = METRICS[:5]
EDIT = METRICS[5:]
LIMITS = {"core": .005, "rim": .01, "full": .01, "blocked": .005, "arrive": .01, "old": .005}
DRAWS, SEED = 10000, 20270101
EPS = 1e-12  # Comparison tolerance at inclusive decimal limits.


def _interval(values):
    """Percentile interval for the paired mean, resampling vehicles with replacement."""
    n = len(values)
    if n < 2:
        return None
    if min(values) == max(values):
        return [values[0], values[0]]
    rng = random.Random(SEED)
    draws = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(DRAWS))

    def percentile(q):
        pos = q * (DRAWS - 1)
        i = int(pos)
        return draws[i] + (draws[i + 1] - draws[i]) * (pos - i)

    return [percentile(.025), percentile(.975)]


def _validate(rows):
    seen = set()
    for row in rows:
        actor = row.get("actor") if isinstance(row, dict) else None
        if not isinstance(actor, str) or not actor.strip() or actor != actor.strip() or actor in seen:
            raise ValueError("Missing, malformed or duplicate actor identifier")
        seen.add(actor)
        for side in ("baseline", "candidate"):
            values = row.get(side)
            if not isinstance(values, dict) or set(values) != set(METRICS):
                raise ValueError(f"{actor} {side} requires all eight metrics, use None for N/A")
            for name, value in values.items():
                if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
                    raise ValueError(f"{actor} {side} {name} expected a finite number in [0,1] or None")
    return sorted(rows, key=lambda row: row["actor"])


def _summary(rows, metric):
    lo = metric in LOWER
    missing = {side: [row["actor"] for row in rows if row[side][metric] is None]
               for side in ("baseline", "candidate")}
    pairs = [(row["actor"], row["baseline"][metric], row["candidate"][metric])
             for row in rows if all(row[s][metric] is not None for s in missing)]
    n = len(pairs)
    out = dict(n=n, missing=missing, lower_is_better=lo, baseline=None, candidate=None,
               delta=None, ci95=None, improved=None, worst_actor=None, worst_delta=None)
    if not n:
        return out
    diff = [c - b for _, b, c in pairs]
    worst = (max if lo else min)(range(n), key=diff.__getitem__)
    out.update(baseline=math.fsum(b for _, b, _ in pairs) / n,
               candidate=math.fsum(c for _, _, c in pairs) / n,
               delta=math.fsum(diff) / n, ci95=_interval(diff),
               improved=sum(d < 0 if lo else d > 0 for d in diff),
               worst_actor=pairs[worst][0], worst_delta=diff[worst])
    return out


def assess(rows):
    """Return an auditable screen. N/A edit tests are listed and never scored as zero.

    The five reconstruction measures require paired data. Apply edit guardrails
    wherever evaluable and withhold passage if the whole edit group is absent.
    A single vehicle gives a point estimate only, never interval evidence.
    """
    ordered = _validate(list(rows))
    metrics = {name: _summary(ordered, name) for name in METRICS}
    na = [name for name in METRICS if not metrics[name]["n"]]
    reasons = [f"{name} 缺少有效配对车辆" for name in REQUIRED if name in na]
    if all(name in na for name in EDIT):
        reasons.append("三项编辑检查均无有效配对车辆")
    for name, limit in LIMITS.items():
        delta = metrics[name]["delta"]
        if delta is not None and (delta if name in LOWER else -delta) > limit + EPS:
            reasons.append(f"{name} 平均退化超过 {limit:g}")
    full = metrics["full"]
    if full["worst_delta"] is not None and full["worst_delta"] < -.03 - EPS:
        reasons.append(f"{full['worst_actor']} 的 full 下降超过 0.03")
    evidence = []
    for name in ("exterior", "ray"):
        item = metrics[name]
        if item["delta"] is not None and item["delta"] >= 0:
            reasons.append(f"{name} 均值没有改善")
        if item["ci95"] is not None and item["ci95"][1] < 0:
            evidence.append(name)
    if not evidence:
        reasons.append("exterior 和 ray 均未得到上界严格小于 0 的 95% 区间")
    return dict(scope="small_validation_only", actors=len(ordered), metrics=metrics, unavailable=na,
                bootstrap=dict(unit="paired_vehicle", draws=DRAWS, seed=SEED, method="percentile"),
                significant_improvements=evidence, reasons=reasons, pass_screen=not reasons)


def _self_test():
    from copy import deepcopy

    baseline = dict.fromkeys(METRICS, .5)
    candidate = dict(core=.495, rim=.49, full=.49, exterior=.39, ray=.4,
                     blocked=.505, arrive=.49, old=.505)
    rows = [dict(actor=f"a{i}", baseline=baseline.copy(), candidate=candidate.copy()) for i in range(4)]
    result = assess(rows)
    assert result["pass_screen"] and result["metrics"]["ray"]["improved"] == 4
    assert not assess([])["pass_screen"] and assess([])["metrics"]["full"]["delta"] is None
    assert not assess(rows[:1])["pass_screen"]
    for name in LIMITS:
        test = deepcopy(rows)
        test[0]["candidate"][name] += .001 if name in LOWER else -.001
        assert not assess(test)["pass_screen"], name
    test = deepcopy(rows)
    for r in test:
        r["candidate"]["full"] = .5
    test[0]["candidate"]["full"] = .47
    assert assess(test)["pass_screen"]
    test[0]["candidate"]["full"] = .469
    result = assess(test)
    assert not result["pass_screen"] and result["metrics"]["full"]["worst_actor"] == "a0"
    test = deepcopy(rows)
    test[0]["baseline"]["old"] = test[1]["candidate"]["old"] = None
    result = assess(test)
    old = result["metrics"]["old"]
    assert old["n"] == 2 and old["missing"] == {"baseline": ["a0"], "candidate": ["a1"]}
    assert old["worst_actor"] == "a2" and old["improved"] == 0
    for row in test:
        row["candidate"].update(dict.fromkeys(EDIT))
    result = assess(test)
    assert not result["pass_screen"] and result["unavailable"] == list(EDIT)
    assert result["metrics"]["old"]["improved"] is None
    json.dumps(result, allow_nan=False)
    test = deepcopy(rows)
    for name in ("exterior", "ray"):
        test[0]["candidate"][name] = .7
    result = assess(test)
    assert result == assess(test[::-1]) and not result["pass_screen"]
    assert all(result["metrics"][m]["delta"] < 0 for m in ("exterior", "ray"))
    test[0]["candidate"]["ray"] = .4
    assert assess(test)["pass_screen"]
    test[0]["candidate"]["exterior"] = .95
    assert not assess(test)["pass_screen"]
    for bad in (True, -.01, 1.001, float("nan"), float("inf"), "0.9"):
        test[0]["candidate"]["core"] = bad
        try:
            assess(test)
        except ValueError:
            continue
        raise AssertionError("Invalid value accepted")
    try:
        assess(rows + rows)
    except ValueError:
        return
    raise AssertionError("Duplicate actor accepted")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Self-test requires enabled assertions")
    _self_test()
    print("PASS paired vehicle screen")
