"""Bind the tested offline report to source hashes and formal records."""
from pathlib import Path
import json, sys, shutil, os, platform
from .run import sha as digest, save
from engine.road import ROOT


def finish(out):
    dst = ROOT / "reports"
    qa = json.loads((out / "browser_check.json").read_text())
    audit = json.loads((out / "audit.json").read_text())
    assert qa["passed"] and audit["passed"] and qa["run"] == audit["run"] == out.name
    assert qa["page_sha256"] == digest(dst / "index.html")
    assert qa["viewer_sha256"] == digest(out / "viewer.json")
    assert audit["summary_sha256"] == digest(out / "summary.json")
    assert audit["native_sha256"] == digest(out / "fcd_audit.json")
    assert not qa["console_errors"] and not qa["external_requests"]
    preview = ROOT / ".tools/viewer-1440.png"
    assert digest(preview) == qa["views"][0]["screenshot_sha256"]
    assert not os.getenv("CUDA_VISIBLE_DEVICES") and len(os.sched_getaffinity(0)) <= 2
    shutil.copyfile(preview, dst / "preview.png")
    files = ["audit.json", "summary.json", "fcd_audit.json", "browser_check.json"]
    for item in files:
        shutil.copyfile(out / item, dst / item)
    source = {}
    for glob in [
        "run.sh",
        "scenarios/sumo.json",
        "setup.sh",
        "env.sh",
        "requirements.txt",
        "agents/*.py",
        "engine/*.py",
        "evaluation/*.py",
        "tests/*.py",
        "visualization/*.*",
    ]:
        for file in sorted(ROOT.glob(glob)):
            source[str(file.relative_to(ROOT))] = digest(file)
    receipt = dict(
        run=out.name,
        python=platform.python_version(),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        source_sha256=source,
        backend=audit["backend"],
        network_sha256=digest(out / "road.net.xml"),
        prefix_sha256=digest(out / "prefix.json"),
        passed=True,
        report_sha256={n: digest(dst / n) for n in files + ["index.html", "preview.png", "查看回放.ipynb"]},
    )
    save(out / "receipt.json", receipt, True)
    shutil.copyfile(out / "receipt.json", dst / "receipt.json")
    print("Verified offline report", qa["page_sha256"])


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
