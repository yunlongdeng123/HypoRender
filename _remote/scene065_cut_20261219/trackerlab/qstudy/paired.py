"""Replay the regular three-camera observations, restoring one prefix for every intervention."""
import sys
import time
import resource
import re
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T = ROOT.parent
J = T.parent
sys.path[:0] = [str(T / "diag"), str(T), str(J)]
from inputs import read, sha, triplet, CV_ORDER
from sweep import measure, agree, world, benchmark, INDEX
from world import write

SOURCES = {60: "probe", 70: "short", 75: "short", 80: "short", 95: "probe"}


def front(base, path, digest):
    inputs = {k: (J / row["path"], row["sha256"]) for k, row in base["views"].items()}
    inputs["front"] = (path, digest)
    out = triplet(inputs)
    assert all(out["views"][k] == base["views"][k] for k in CV_ORDER[1:])
    return out


def inventory():
    import cv2
    cv2.setNumThreads(1)
    sys.path.insert(0, str(J / "recamguard"))
    import runner as g
    import prefix075 as causal
    assert sha(T / "inputs.json") == INDEX
    idx = read(T / "inputs.json")
    assert sha(J / idx["case"] / "rollout.json") == idx["rollout"]
    bank = {}
    receipts = {}
    for case in ("probe", "short"):
        status = g.readiness(case)
        assert not status["rejected"] and status["approved"] == len(g.CASES[case])
        for row in status["inputs"]:
            receipts[f"{case}_{row['raw']}"] = row["binding"]["admission"]
    original, items = causal.prepare()
    evidence = read(causal.BASE / "comparison.json")
    assert evidence["original_exact_rgb"] and evidence["states"] == [59, 75]
    for i, case in SOURCES.items():
        f = idx["frames"][i // 5]
        v = f["variants"]
        b = g.binding(case, i)
        assert b["sensor"] == f["sensor_sha256"] and b["card"]["timestamp_us"] == f["timestamp_us"]
        assert all(b["receipt"]["views"][k]["owner_px"]["a17"] == 0 for k in CV_ORDER[1:])
        assert g.sha(b["clean"]) == v["clean"]["views"]["front"]["sha256"]
        assert g.sha(b["source"]) == b["card"]["source"]
        assert g.sha(b["native"]) == v["native"]["views"]["front"]["sha256"]
        # Hold both side views at their actual values, including the causal ground correction.
        arms = dict(actual=v["actual"], native_front=front(v["actual"], b["native"], b["card"]["native"]),
                    clean=front(v["actual"], b["clean"], b["card"]["clean"]),
                    qwen=front(v["actual"], b["source"], b["card"]["source"]))
        assert arms["clean"] == v["clean"]
        if i == 75:
            for name in ("baseline", "last", "nine"):
                request = causal.build(name, items)
                row, = g.result(request)["outputs"]
                base = causal.BASE / name
                old = evidence["records"][name]
                assert old["receipt"] == sha(base / "receipt.json") and not old["audit"]["reject"]
                assert row["position"] == 68 and row["raw"] == row["latest_input"] == 75 and not row["uses_future"]
                path = base / "raw075.png"
                assert sha(path) == row["sha256"] == old["sha256"]
                src = b["clean"] if name == "baseline" else b["source"]
                audit = g.frame(g.rgb(b["native"]), g.rgb(b["clean"]), g.rgb(src), g.rgb(path), b["mask"])
                assert not audit["reject"]
                alt = front(v["actual"], path, row["sha256"])
                if name == "baseline":
                    assert alt["bgr"] == v["actual"]["bgr"]
                else:
                    arms[name] = alt
            assert v["nine"] == arms["nine"]
            check = read(J / "trackwhy/isolated075_qwen.json")
            assert check["intervention"]["pixels"] == [r["variants"]["actual"]["bgr"] for r in idx["frames"][:15]] + [arms["qwen"]["bgr"]]
        assert len({row["bgr"] for row in arms.values()}) == len(arms)
        bank[str(i)] = arms
    return dict(index=INDEX, cases=bank, admission=receipts, causal=sha(causal.BASE / "comparison.json"),
                code=sha(Path(__file__)), side_views="actual", applied_actions=0)


def replay(policy, bank, start, ticks, output, device):
    frames = read(T / "inputs.json")["frames"]
    states = read(J / "work/diff115/L1/rollout.json")["states"]
    scene = world.Scene()
    policy.reset()
    history, rows, controls = [], [], []
    initial = time.monotonic()
    first = frames[0]

    def observe(frame, arm, variant):
        i = frame["raw"]
        prediction = policy.run(frame, variant, first)
        assert prediction["bgr"] == variant["bgr"]
        match = measure(prediction, benchmark.actors(scene, states[i]), "a17", policy.pre)
        result = dict(raw=i, arm=arm, bgr=prediction["bgr"], a17=match,
                      plan=prediction["plan"], prefix_steps=len(history))
        print(i, arm, match.get("query", match)["score"], match["hit"], round(time.monotonic()-initial, 1), flush=True)
        return result

    for i in range(start, max(ticks) + 1, 5):
        frame = frames[i // 5]
        assert frame["raw"] == i
        actual = frame["variants"]["actual"]
        if i in ticks:
            saved = policy.snapshot()
            branches = bank[str(i)]
            assert branches["actual"] == actual
            baseline = observe(frame, "actual", actual)
            rows.append(baseline)
            for arm, variant in branches.items():
                if arm == "actual":
                    continue
                policy.restore(saved)
                rows.append(observe(frame, arm, variant))
            policy.restore(saved)
        next_step = observe(frame, "history", actual)
        if i in ticks:
            controls.append(agree(baseline, next_step))
            if policy.name == "uniad":
                u, v = [r["a17"]["query"] for r in (baseline, next_step)]
                assert u["candidate_id"] == v["candidate_id"] and u["within"] == v["within"]
                if u["within"]:
                    assert abs(u["error_m"] - v["error_m"]) <= .05
        history.append(next_step)
        write(output / f"tick{i:03}.json", dict(history=history, rows=rows, controls=controls))
    return dict(model=policy.name, device=device, weight=policy.weight, history=history,
                observations=rows, controls=controls, forwards=len(history) + len(rows),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, applied_actions=0,
                elapsed=time.monotonic()-initial, source=sha(Path(__file__)))


def main(device, model, mode, label):
    assert __debug__ and re.fullmatch("[a-zA-Z0-9_-]+", label)
    assert device in ("cpu","cuda") and model in ("sd","vad","uniad")
    assert mode in ("short","full","extended")
    inputs = ROOT / "inputs.json"
    prep = read(inputs)
    assert prep == inventory()
    bank = prep["cases"]
    if mode == "extended":
        from extend import merge
        bank = merge(prep)
    output = ROOT / "runs" / label / model
    output.mkdir(parents=True, exist_ok=False)
    from runtime import Policy, torch
    policy = Policy(model, device)
    if device == "cpu":
        torch.set_num_threads(2 if model == "vad" else 1)
    assert policy.weight == read(T / "diag/precheck.json")["weights"][model]["sha256"]
    start, ticks = (60, [75]) if mode == "short" else (0, list(SOURCES))
    result = replay(policy, bank, start, ticks, output, device)
    result.update(inputs_sha256=sha(inputs), mode=mode, boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    if device == "cuda":
        torch.cuda.synchronize()
        result["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    write(output / "complete.json", result)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prep = inventory()
        target = ROOT / "inputs.json"
        if target.exists():
            assert read(target) == prep
        else:
            write(target, prep)
        print("verified", sha(target), list(prep["cases"]))
    else:
        main(*sys.argv[1:])
