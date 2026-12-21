"""Full-source Qwen/ReCam endpoints on the frozen L1 history.

preflight checks the archived controls even while the new prefix is unavailable.
--gpu generates only the admitted, missing endpoints. approved() and merge() never
write files, invoke a model, substitute a probe or fall back to the 9-frame arm.
"""
import argparse
import json
import os
from pathlib import Path

import causal
from causal import g, require, service_run

D = Path(__file__).resolve().parent
ADMITTED = D / "window_admitted.json"
SNAPSHOT = D / "window.json"
BASE = g.D / "runs/qstudy_window_v1"
ENDS = (75, 80)
ARM = "seventeen"


def inputs():
    """Validate the complete union once, including the raw066 -> raw067 transition."""
    require(__debug__ and g.J == D.parent.parent and set(ENDS).issubset(g.decision_ticks()),
            "wrong episode or optimized Python")
    prefix_ready = ADMITTED.is_file()
    if prefix_ready:
        import window_source as ws
        require(ws.ADMITTED == ADMITTED and ADMITTED.resolve() == ADMITTED, "prefix manifest")
    bars, proof, prev = {}, {}, None
    for i in range(59, 81):
        if i < 67 and not prefix_ready:
            # Only bind the condition here. An isolated probe, including raw060, cannot
            # replace any part of the newly admitted contiguous prefix.
            b = g.state(i, load_maps=False)
            b.update(condition=b["clean"])
            proof[str(i)] = dict(status="pending", reason="awaiting_window_admission", card=b["card"])
            bars[i] = b
            continue
        if i < 67:
            b = ws.binding(i)
            home = D / "window_diff/prefix/admitted"
        else:
            b = g.binding("short", i)
            home = g.J / "cutgate/short/admitted"
        q = home / f"raw{i:03}" / "front.png"
        receipt = q.with_name("receipt.json")
        require(b["raw"] == i and b["root"] == g.L / f"raw{i:03}" and
                b["source"] == q == q.resolve() and b["condition"] == b["clean"] and
                b["card"]["admission"] == g.sha(receipt) and b["card"]["source"] == g.sha(q) and
                b["card"]["condition"] == b["card"]["clean"] == g.sha(b["clean"]),
                f"raw{i:03} input binding")
        diff = (g.rgb(q) != g.rgb(b["clean"])).any(axis=2)
        require(diff.any() and not diff[~b["mask"]].any(), f"raw{i:03} changed support")
        mark, prev = g.inspect_input(b, prev)
        proof[str(i)] = dict(status="rejected" if mark["reject"] else "approved",
                             card=b["card"], time=mark["time"], reject=mark["reject"])
        bars[i] = b
    return bars, proof


def validate(rows, t, service):
    ticks = list(range(t - 16, t + 1))
    require(t in ENDS and [r["raw"] for r in rows] == ticks == service["inputs"], "context drift")
    require([r["condition_sha256"] for r in rows] == service["input_sha256"], "condition drift")
    for row in rows:
        i = row["raw"]
        home = D / "window_diff/prefix/admitted" if i < 67 else g.J / "cutgate/short/admitted"
        key = f"raw{i:03}"
        card = row["binding"]
        require(row["condition"] == str(g.L / key / "front.png") and
                row["source"] == str(home / key / "front.png") and
                card["raw"] == i and card["camera"] == "front" and
                card["clean"] == card["condition"] == row["condition_sha256"] and
                card["source"] == row["source_sha256"] != row["condition_sha256"],
                f"raw{i:03} expected Qwen source + L1 clean condition")


def request(t, bars, service):
    rows = [dict(raw=b["raw"], source=str(b["source"]), condition=str(b["clean"]),
                 source_sha256=b["card"]["source"], condition_sha256=b["card"]["clean"],
                 binding=b["card"]) for b in bars]
    validate(rows, t, service)
    code = dict(g.code(), assay=g.sha(Path(__file__)), causal=g.sha(Path(causal.__file__)),
                source=g.sha(D / "window_source.py"), admission=g.sha(ADMITTED))
    return dict(stage="qstudy_window", arm=ARM, inputs=rows, code=code,
                review_clip=False, out=str(BASE / f"end{t:03}" / ARM))


def endpoint(t, cache, proof, control, gpu):
    ticks = list(range(t - 16, t + 1))
    bars = [cache[i] for i in ticks]
    require(g.consecutive(bars) == ticks, "history order")
    b = bars[-1]
    path, doc = b["root"] / "recam.png", b["root"] / "diffusion.json"
    rec = g.read(doc)
    require(rec["grid"] == "hold121" and rec["length"] == 121 and rec["diffusion"], "L1 grid")
    old = service_run(g.L, rec, ticks, path, g.SERVICE)
    actual = g.rgb(path)
    baseline = causal.verify_output(t, "baseline", [], b, actual, path, doc, rec, "L1_service")
    value = control["cases"][str(t)]
    require(old["readout"] == 68 and old["inputs_digest"] == value["condition_digest"] and
            value["sensor"] == b["sensor"] and value["arms"]["baseline"]["sha256"] == baseline["sha256"],
            "causal control changed")
    require([r["card"]["clean"] for r in bars] == rec["input_sha256"], "original conditions changed")
    for i in ticks[-9:]:
        require(proof[str(i)]["card"] == control["admissions"][str(i)]["card"],
                "9-frame Qwen suffix changed")
    missing = [i for i in ticks if proof[str(i)]["status"] == "pending"]
    bad = [i for i in ticks if proof[str(i)]["status"] == "rejected"]
    item = dict(raw=t, history=ticks, sensor=b["sensor"], condition_digest=old["inputs_digest"],
                actual_sha256=baseline["sha256"], suffix=ticks[-9:], added_vs_nine=ticks[:-9],
                missing=missing, input_rejected=bad)
    if bad:
        return dict(item, **causal.missing("rejected", "source_gate", ticks), source_faults=bad)
    if missing:
        return dict(item, **causal.missing("pending", "awaiting_window_admission", ticks))
    req = request(t, bars, rec)
    out = Path(req["out"])
    item["request_sha256"] = causal.digest(req)
    if not out.exists():
        g.worker_preflight(req)
        if gpu is None:
            return dict(item, **causal.missing("pending", "requires_gpu", ticks))
        print(f"ReCam raw{t:03} full source raw{ticks[0]:03}–{t:03}", flush=True)
        gpu.forward(req)
    report = g.result(req)
    row, = report["outputs"]
    require(row["raw"] == row["latest_input"] == t and not row["uses_future"] and row["position"] == 68,
            "future output or readout drift")
    item.update(causal.verify_output(t, ARM, ticks, b, actual, out / f"raw{t:03}.png",
                                     out / "receipt.json", report, "qstudy_window"))
    return item


def inspect(gpu=None):
    control = g.read(causal.SNAPSHOT)
    require(control["code"] == g.sha(Path(causal.__file__)) and control["upstream"] == g.code(),
            "refresh causal controls")
    cache, proof = inputs()
    cases = {str(t): endpoint(t, cache, proof, control, gpu) for t in ENDS}
    state = {key: [t for t in ENDS if cases[str(t)]["status"] == key]
             for key in ("pending", "approved", "rejected")}
    return dict(schema=1, assay="offline_L1_front_only", camera="front", applied_actions=0,
                code=g.sha(Path(__file__)), upstream=g.code(), causal=control["code"],
                prefix_manifest=g.sha(ADMITTED) if ADMITTED.is_file() else None, admissions=proof,
                grid=121, readout=68, steps=12, seed=0, inputs=17, resolution=[480, 320],
                source="Qwen_17", condition="clean", cases=cases, **state)


def approved():
    data = inspect()
    require(data == g.read(SNAPSHOT), "run window.py preflight to refresh window.json")
    return {t: data["cases"][str(t)]["path"] for t in data["approved"]}


def merge(bank, allow_pending=False):
    """Add only validated 17-source views to the existing fixed-history replay bank."""
    import paired as p
    ready = approved()
    data = g.read(SNAPSHOT)
    require(allow_pending or not data["pending"], f"full windows pending: {data['pending']}")
    result = {key: dict(value) for key, value in bank.items()}
    for t, path in ready.items():
        arms = result[str(t)]
        item = data["cases"][str(t)]
        require(arms["actual"]["views"]["front"]["sha256"] == item["actual_sha256"] and
                arms["qwen"]["views"]["front"]["sha256"] == data["admissions"][str(t)]["card"]["source"]
                and item["qwen_frames"] == list(range(t - 16, t + 1)), "policy observation mismatch")
        if "nine" in arms:
            ref = g.read(causal.SNAPSHOT)["cases"][str(t)]["arms"]["nine"]
            require(ref["status"] == "approved" and ref["qwen_frames"] == item["suffix"] and
                    ref["sha256"] == arms["nine"]["views"]["front"]["sha256"], "9-frame control mismatch")
        view = p.front(arms["actual"], Path(path), item["sha256"])
        require(ARM not in arms or arms[ARM] == view, "conflicting window output")
        arms[ARM] = view
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("preflight",), nargs="?")
    cli.add_argument("--gpu", action="store_true")
    args = cli.parse_args()
    require(not (args.gpu and args.mode), "preflight cannot run inference")
    weights = g.VENVPY.parent.parent.parent / "weights"
    require(os.access(g.VENVPY, os.X_OK) and all((weights / x).stat().st_size for x in g.MODELS),
            "missing ReCam assets")
    data = inspect()
    if args.gpu and any(x["reason"] == "requires_gpu" for x in data["cases"].values()):
        require(Path("/dev/nvidia0").is_char_device(), "no GPU attached")
        worker = g.GPU()
        try:
            data = inspect(worker)
        finally:
            worker.close()
    tmp = SNAPSHOT.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")))
    tmp.replace(SNAPSHOT)
    print({t: (row["status"], row["reason"], row["missing"], row["input_rejected"])
           for t, row in data["cases"].items()})
    require(not args.gpu or not data["pending"], "missing admitted Qwen inputs")


if __name__ == "__main__":
    main()
