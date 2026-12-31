"""Paired diagnostics for one camera cohort with fixed full-evaluation weights."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from math import fsum, isfinite
from numbers import Integral, Real


def _number(x, label):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError(f"{label} must be a finite real number")
    return float(x)


def _integer(x, label, minimum):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(x)


def _validate(rows):
    data, seen, arms = [], set(), {}
    for r in rows:
        if not isinstance(r, Mapping):
            raise ValueError("each observation must be a mapping")
        actor = r.get("actor")
        if not isinstance(actor, str) or not actor:
            raise ValueError("missing actor")
        raw = _integer(r.get("raw"), "raw", 0)
        if (actor, raw) in seen:
            raise ValueError(f"duplicate observation {(actor, raw)}")
        seen.add((actor, raw))
        row = dict(actor=actor, raw=raw)
        for metric in ("lp", "psnr"):
            values = r.get(metric)
            if not isinstance(values, Mapping) or "native" not in values:
                raise ValueError(f"missing {metric}.native")
            if not all(isinstance(k, str) and k for k in values):
                raise ValueError("method names must be nonempty strings")
            if arms.setdefault(metric, set(values)) != set(values):
                raise ValueError(f"inconsistent methods in {metric} at {(actor, raw)}")
            row[metric] = {k: _number(v, f"{metric}.{k}") for k, v in values.items()}
        data.append(row)
    if not data:
        raise ValueError("no observations")
    return data


def compare(rows, counts, gap):
    """Average by observation. Each 'closed' value is in percentage points.

    Only the supplied observations change. The full actor count, observations
    per actor, and original signed gap stay fixed even in by_actor. Thus the
    per-actor contributions sum to the cohort result. Positive means reduced
    gap for a positive native-minus-reference gap.
    """
    data = _validate(rows)
    gap = _number(gap, "gap")
    if not gap:
        raise ValueError("zero gap has no defined relative closure")
    if not isinstance(counts, Mapping) or not counts:
        raise ValueError("missing full actor counts")
    totals = {a: _integer(n, f"count for {a}", 1) for a, n in counts.items()}
    for actor, n in Counter(r["actor"] for r in data).items():
        if totals.get(actor, 0) < n:
            raise ValueError(f"missing or insufficient count for {actor}")

    def aggregate(subset):
        result = {"n": len(subset)}
        for metric in ("lp", "psnr"):
            result[metric] = {
                arm: fsum(r[metric][arm] for r in subset) / len(subset)
                for arm in data[0][metric]
            }
        result["closed"] = {
            arm: 100 * fsum(
                (r["lp"]["native"] - r["lp"][arm]) / totals[r["actor"]]
                for r in subset
            ) / len(totals) / gap
            for arm in data[0]["lp"]
        }
        return result

    groups = defaultdict(list)
    for r in data:
        groups[r["actor"]].append(r)
    return {**aggregate(data), "by_actor": {a: aggregate(v) for a, v in groups.items()}}


def paired(rows, trial, ref):
    """Return signed trial minus reference means and strict win counts.

    leave10 is [min, max] of observation-average LPIPS deltas after removing
    each occupied raw//10 block across all actors. One occupied block gives
    None. This is a deletion sensitivity range, not a confidence interval.
    """
    data = _validate(rows)
    for metric in ("lp", "psnr"):
        for arm in (trial, ref):
            if arm not in data[0][metric]:
                raise ValueError(f"missing {metric}.{arm}")
    lp, psnr = [], []
    actors, blocks = defaultdict(list), defaultdict(list)
    for r in data:
        delta = r["lp"][trial] - r["lp"][ref]
        lp.append(delta)
        psnr.append(r["psnr"][trial] - r["psnr"][ref])
        actors[r["actor"]].append(delta)
        blocks[r["raw"] // 10].append(delta)
    n = len(data)
    total = fsum(lp)
    leave = [(total - fsum(v)) / (n - len(v)) for v in blocks.values() if len(v) < n]
    return {
        "delta": total / n,
        "wins": sum(d < 0 for d in lp),
        "n": n,
        "psnr_delta": fsum(psnr) / n,
        "psnr_wins": sum(d > 0 for d in psnr),
        "leave10": [min(leave), max(leave)] if leave else None,
        "actor_delta": {a: fsum(v) / len(v) for a, v in actors.items()},
    }
