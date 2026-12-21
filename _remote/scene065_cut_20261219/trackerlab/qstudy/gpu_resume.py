"""Recover one exact, completed ReCam request in a fresh GPU worker."""
from pathlib import Path
import argparse
import os
import numpy as np
import causal

g = causal.g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    receipt = args.receipt.resolve(strict=True)
    report = args.report.resolve()
    assert (g.D / "runs") in receipt.parents and receipt.name == "receipt.json"
    assert (causal.HERE / "runs") in report.parents and not report.exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and Path("/dev/nvidia0").is_char_device()
    old = g.read(receipt)
    request = old["request"]
    g.result(request)
    assert not request["review_clip"] and len(old["outputs"]) == 1
    current_boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    assert old["boot"] == current_boot
    out = g.D / "runs" / "qstudy_smoke" / g.sha(receipt)
    retry = dict(request, out=str(out))
    worker = g.GPU()
    try:
        new = worker.forward(retry)
    finally:
        worker.close()
    raw = request["inputs"][-1]["raw"]
    row, = new["outputs"]
    assert new["boot"] == current_boot and row["raw"] == raw
    assert row["position"] == old["outputs"][0]["position"]
    name = f"raw{raw:03}.png"
    before = g.rgb(receipt.parent / name)
    after = g.rgb(out / name)
    diff = np.abs(before.astype(np.int16) - after.astype(np.int16))
    assert before.shape == after.shape == (320, 480, 3)
    identical = not diff.any()
    outcome = dict(boot=current_boot, sha256=g.sha(receipt), replay_sha256=g.sha(out/"receipt.json"),
                   raw=raw, position=row["position"], rgb_exact=identical, max_abs=int(diff.max()),
                   mean_abs=float(diff.mean()),
                   seconds=new["seconds"], peak_reserved=new["peak_reserved"],
                   counted_as_main_result=False)
    g.write(report, outcome)
    assert identical, outcome
    print("verified cold replay", raw, outcome["seconds"], flush=True)


if __name__ == "__main__":
    main()
