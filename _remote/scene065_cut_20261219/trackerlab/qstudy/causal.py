"""Offline front-camera interventions, with the actual L1 ReCam context held fixed.

Run with the UniAD venv and no arguments to preflight. --gpu fills only missing
guided endpoints. approved() rechecks inputs and receipts without running a model
or writing files, returning {raw_int: {arm: absolute_png}}. Never use on a new pose.
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
J = HERE.parent.parent
sys.path[:0] = [str(J / "recamguard"), str(J)]
import runner as g
import prefix075
from recamguard.audit import service_run
from guard import require

BASE = g.D / "runs/qstudy_causal_v1"
SNAPSHOT = HERE / "causal.json"
TICKS = (60, 70, 75, 80, 95)
COUNTS = dict(baseline=0, last=1, four=4, nine=9)


def digest(obj):
    return g.h(json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode())


def sources():
    """The admitted short run is contiguous. Never join it to an isolated probe."""
    require(__debug__ and J == g.J and g.D == J / "recamguard", "unexpected import context")
    require(set(TICKS).issubset(g.decision_ticks()), "non-decision endpoint")
    require(g.CASES["short"] == list(range(67, 84)), "short run changed")
    cache, checks = {}, {}
    prev = None
    for i in [60, *range(67, 81), 95]:
        stage = "short" if i in g.CASES["short"] else "probe"
        b = g.binding(stage, i)
        check, prev = g.inspect_input(b, prev if 67 < i <= 80 else None)
        require(not check["reject"], f"raw{i:03} Qwen rejected")
        cache[i] = b
        checks[str(i)] = dict(stage=stage, card=b["card"], time=check["time"])
    for t in TICKS:
        for i in range(t - 16, t + 1):
            if i not in cache:
                b = g.state(i, load_maps=False)
                b.update(source=b["clean"], condition=b["clean"])
                cache[i] = b
    return cache, checks


def menu(t):
    n = min(9, t - 66) if t in g.CASES["short"] else 1
    return {k: list(range(t - size + 1, t + 1))
            for k, size in COUNTS.items() if size in (0, 1, n)}


def request(t, arm, bars, ids):
    if t == 75:
        req = prefix075.build(arm, bars)
    else:
        rows = []
        for b in bars:
            s = b["source"] if b["raw"] in ids else b["clean"]
            rows.append(dict(raw=b["raw"], binding=b["card"], source=str(s),
                             condition=str(b["clean"]), source_sha256=g.sha(s),
                             condition_sha256=b["card"]["clean"]))
        req = dict(stage="qstudy", arm=arm, review_clip=False, inputs=rows,
                   out=str(BASE / f"end{t:03}" / arm), code=dict(g.code(), assay=g.sha(Path(__file__))))
    changed = [r["raw"] for r in req["inputs"] if r["source_sha256"] != r["condition_sha256"]]
    require(changed == ids, "wrong source substitution")
    for row, b in zip(req["inputs"], bars):
        key = "source" if b["raw"] in ids else "clean"
        require(row["condition"] == str(b["clean"]) and row["condition_sha256"] == b["card"]["clean"]
                and row["source"] == str(b[key]) and row["source_sha256"] == b["card"][key],
                "source or condition mismatch")
    return req


def verify_output(t, arm, ids, b, original, path, proof, rec, origin):
    clean, q, m = g.rgb(b["clean"]), g.rgb(b["source"]), b["mask"]
    y = g.rgb(path)
    check = g.frame(g.rgb(b["native"]), clean, q if ids else clean, y, m)
    reject = check["reject"]
    if arm == "baseline":
        require((original == y).all() and not reject, "actual endpoint gate")
    return dict(status="rejected" if reject else "approved", origin=origin,
                planned_qwen_frames=ids, qwen_frames=ids, reason=reject or None, reject=reject,
                path=str(path) if not reject else None, sha256=g.sha(path), receipt=g.sha(proof),
                receipt_path=str(proof), rgb_sha256=g.h(y.tobytes()), audit=check,
                paired=g.paired(clean, q, original, y, m) if ids else None,
                seconds=rec["seconds"], latest_input=t, uses_future=False, position=68)


def missing(status, reason, ids=None):
    return dict(status=status, reason=reason, planned_qwen_frames=ids, qwen_frames=None,
                path=None, sha256=None, receipt=None, reject=None, audit=None)


def endpoint(t, cache, gpu):
    ticks = list(range(t - 16, t + 1))
    plan = menu(t)
    suffix = max(plan.values(), key=len)
    bars = []
    for i in ticks:
        b = cache[i]
        if i not in suffix and b["source"] != b["clean"]:
            # Earlier isolated probes do not belong to this suffix. Preserve the original
            # plain sensor binding, including raw060 in the archived raw059–075 request.
            card = {k: v for k, v in b["card"].items()
                    if k not in ("source", "condition", "admission", "attempt")}
            b = dict(b, source=b["clean"], card=card)
        bars.append(b)
    require(g.consecutive(bars) == ticks, "L1 history")
    b = bars[-1]
    actual, proof = b["root"] / "recam.png", b["root"] / "diffusion.json"
    rec = g.read(proof)
    require(rec["grid"] == "hold121" and rec["length"] == 121 and rec["diffusion"], "service grid")
    old = service_run(g.L, rec, ticks, actual, g.SERVICE)
    require(old["readout"] == 68, "original readout")
    original = g.rgb(actual)
    arms = {"baseline": verify_output(t, "baseline", [], b, original, actual, proof, rec, "L1_service")}
    if t == 75:
        archive = g.read(prefix075.BASE / "comparison.json")
        require(archive["original_exact_rgb"] and archive["original"] == old and
                archive["code"] == g.sha(Path(prefix075.__file__)), "archived comparison changed")
    for arm in COUNTS:
        if arm not in plan:
            reason = ("isolated_probe_no_contiguous_prefix" if t in (60, 95) else
                      "short_starts_at_067" if t == 70 else "only_longest_prefix_up_to_nine")
            arms[arm] = missing("not_scheduled", reason)
            continue
        if arm == "baseline" and t != 75:
            continue
        ids = plan[arm]
        req = request(t, arm, bars, ids)
        out = Path(req["out"])
        if not out.exists():
            require(t != 75, "missing historical raw075 receipt")
            g.worker_preflight(req)
            if gpu is None:
                arms[arm] = dict(missing("pending", "requires_gpu", ids), request_sha256=digest(req))
                continue
            print(f"ReCam raw{t:03} {arm} source={ids}", flush=True)
            gpu.forward(req)
        report = g.result(req)
        row, = report["outputs"]
        require(row["raw"] == row["latest_input"] == t and not row["uses_future"]
                and row["position"] == 68, "wrong endpoint")
        path = out / f"raw{t:03}.png"
        item = verify_output(t, arm, ids, b, original, path, out / "receipt.json", report,
                             "prefix075" if t == 75 else "qstudy")
        item.update(request_sha256=digest(req))
        if t == 75:
            previous = archive["records"][arm]
            require(all(item[k] == previous[k] for k in ("receipt", "sha256", "qwen_frames", "audit")),
                    "raw075 regression")
        if arm == "baseline":
            # The files use different PNG encoders. Compare decoded RGB, return the real endpoint.
            arms[arm]["replay"] = dict(receipt=item["receipt"], sha256=item["sha256"], exact_rgb=True)
        else:
            arms[arm] = item
    return dict(raw=t, history=ticks, condition_digest=old["inputs_digest"], sensor=b["sensor"],
                arms=arms)


def inspect(gpu=None):
    cache, admissions = sources()
    out = {str(t): endpoint(t, cache, gpu) for t in TICKS}
    groups = {key: [[int(t), name] for t, case in out.items()
                    for name, row in case["arms"].items() if row["status"] == key]
              for key in ("approved", "pending", "rejected", "not_scheduled")}
    require(sum(map(len, groups.values())) == 20 and len(groups["not_scheduled"]) == 7, "coverage")
    return dict(schema=1, assay="offline_L1_front_only", code=g.sha(Path(__file__)), upstream=g.code(),
                camera="front", applied_actions=0, grid=121, readout=68, steps=12, seed=0,
                inputs=17, resolution=[480, 320], condition="clean", source="clean_except_qwen_frames",
                admissions=admissions, cases=out, **groups)


def approved():
    """Read-only. Missing, unscheduled and rejected arms are absent, never filled by baseline."""
    current = inspect()
    require(current == g.read(SNAPSHOT), "refresh causal.json with causal.py before replay")
    return {int(t): {name: item["path"] for name, item in case["arms"].items()
                     if item["status"] == "approved"} for t, case in current["cases"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="generate missing guided endpoints")
    args = parser.parse_args()
    work = g.VENVPY.parent.parent.parent / "weights"
    require(os.access(g.VENVPY, os.X_OK) and all((work / name).stat().st_size > 0 for name in g.MODELS),
            "ReCam environment or weights missing")
    data = inspect()
    if args.gpu and data["pending"]:
        require(Path("/dev/nvidia0").is_char_device(), "no GPU attached")
        worker = g.GPU()
        try:
            data = inspect(worker)
        finally:
            worker.close()
        require(not data["pending"], "incomplete run")
    tmp = SNAPSHOT.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")))
    tmp.replace(SNAPSHOT)
    print(json.dumps({k: data[k] for k in ("approved", "pending", "rejected", "not_scheduled")}))


if __name__ == "__main__":
    main()
