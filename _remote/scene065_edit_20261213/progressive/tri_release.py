"""Verify completed triplets from receipts, independently of queue exit codes."""
import argparse
import os
import time
import re
from pathlib import Path
from tri_series import LOG, folder, ORDER, existing, sha, read, require, save, MODEL, CAM
from tri_follow import post
from tri_cut import valid
from tri_register import profile


def release_root(case):
    base=folder(case)
    if case=="delete_a3":
        return base.with_name("delete_a3_full02")
    return base


def check(case):
    root=release_root(case)
    tri=root/"tri"
    raw=read(tri/"audit.json")
    require(all(existing(root,case,cam) for cam in CAM) and raw["verified"] and
        raw["streams"]=={c:sha(tri/c/"stream.json") for c in CAM},"Raw release mismatch")
    if raw["accepted"]:
        path=tri/"audit.json"
        receipt=LOG/("tri_observation_"+case+".json")
    else:
        path=tri/"align04/audit.json"
        receipt=path.with_name("readout.json")
    audit=read(path)
    if path.parent!=tri:
        require(audit["raw_audit_sha256"]==sha(tri/"audit.json") and audit["streams"]==raw["streams"]
                and valid(raw,audit) and audit["limits"]==raw["limits"] and all(
                    sha(path.parent/"media"/v["file"])==v["sha256"] for v in audit["videos"].values()),
                "Unbound correction")
        for c in CAM:
            rows=read(path.parent/c/"frames.json")
            require(sha(path.parent/c/"frames.json")==audit["aligned"][c] and len(rows["rows"])==199
                    and all(r["raw"]==i and Path(r["path"])==path.parent/c/f"raw{i:03d}.png"
                            and sha(r["path"])==r["sha256"] for i,r in enumerate(rows["rows"])),
                    "Missing or changed corrected images")
    record=read(receipt)
    require(audit["verified"] and audit["accepted"] and audit["sync_pass"] and audit["cross_view_pass"]
            and audit["states_sha256"]==raw["states_sha256"] and audit["timestamp_us"]==raw["timestamp_us"]
            and record["audit_sha256"]==sha(path) and record["audit_pass"] and record["offline_only"]
            and record["case"]==audit["case"]==case and record["count"]==audit["frames"]==199
            and audit["images"]==597 and audit["checkpoint"]==MODEL,"Unverified observation release")
    return dict(root=str(root),audit=str(path),audit_sha256=sha(path),receipt=str(receipt),
                receipt_sha256=sha(receipt),observations_sha256=record["frames_sha256"],
                raw_audit_sha256=sha(tri/"audit.json"),raw_sync=raw["sync_pass"],
                raw_overlap=raw["cross_view_pass"],states_sha256=audit["states_sha256"],
                version=audit.get("version","raw"),first_of_second=audit["first_of_second"],
                sync_pass=True,cross_view_pass=True,frames=199,cameras=list(CAM))


def run(name,watch=None):
    logs=LOG/name
    logs.mkdir(exist_ok=False)
    report=dict(checkpoint=MODEL,cases={},issues={},started=time.time(),offline_only=True,
                pid=os.getpid(),keep_on=True,code=sha(__file__))
    while True:
        controller=read(LOG/watch/"status.json") if watch else {}
        active=watch and "finished" not in controller and Path("/proc",str(controller["pid"])).exists()
        for case in ORDER:
            if case in report["cases"] or case in report["issues"]:
                continue
            tri=release_root(case)/"tri"
            if not (tri/"audit.json").exists():
                continue
            try:
                raw=read(tri/"audit.json")
                if (not (tri/"align04/readout.json").is_file() and profile(raw)
                    and controller.get("issues",{}).get(case)=="Invalid timestamps"):
                    post(case,logs,root=tri.parent)
                if not ((tri/"align04/readout.json").exists() or (LOG/("tri_observation_"+case+".json")).exists()):
                    continue
                report["cases"][case]=check(case)
                print("verified",case,flush=True)
            except Exception as e:
                report["issues"][case]=str(e)
                print("flagged",case,e,flush=True)
        report.update(verified=len(report["cases"])==len(ORDER),updated=time.time(),
                      pending=[c for c in ORDER if c not in report["cases"]])
        save(logs/"release.json",report)
        if report["verified"] or not active:
            break
        time.sleep(45)
    require(report["verified"],"Review missing scenes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--watch")
    a=p.parse_args()
    require(all(not v or re.fullmatch("[A-Za-z0-9_]+",v) for v in [a.name,a.watch]),"Invalid name")
    run(a.name,a.watch)
