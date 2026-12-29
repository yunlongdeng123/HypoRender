"""Validate the observed failure modes before spending a second 10K budget."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "s1_vehicle_b6_20261229"
CANDIDATE = HERE.parent / "s1_vehicle_guarded_20261230"
RUNS = Path("/root/autodl-tmp/_wsjob")
U = RUNS / REFERENCE.name
V = RUNS / CANDIDATE.name


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert sha(CANDIDATE/"frozen.json") == sha(V/"ready.json") == "470db641a644354bc989604e14e999697328e9727e6540bdeb6d237a791fd5fe"
    assert sha(CANDIDATE/"extend/train_z_cpu.json") == "c4d279e0d5e93baee903cdc8cbc9ca0f63887a3c16ed3742c50ddacd9f18bf69"
    assert sha(CANDIDATE/"extend/driver.py") == "472281ebd2adf5c47385d77d749bc8dc0fd69d6ba244aa2ed696025bbeb81b19"
    for name, digest in read(V/"ready.json")["pins"]["extra"].items():
        assert sha(Path(name)) == digest, name
    q = HERE.parent/"s1_vehicle_joint_20261229/recovery_q10/evaluation_q10.json"
    assert sha(q) == "fc3dda6d1e5c297b68cbc9a8102adaa7086d41279646242a3aaaab30bfd28515"
    assert read(q)["status"] == "PASS_INDEPENDENT_Q10_EVALUATION"
    assert not any((V/x).exists() for x in ("run1.pid", "test", "V05", "scale_z", "PAUSE_AFTER_STAGE"))
    assert not (U/"PAUSE_AFTER_STAGE").exists()


def evidence(legs):
    events = [event for leg in legs for event in leg["events"]]
    assert all(not row["missing"] for row in events)
    first, = [r for r in events if r["step"] == 600]
    assert not first["partial_after_restore"] and first["hr_observed_from"] == 500
    unobserved = sum(v["lineage"]["parents_without_observed_hr"] for v in first["actors"].values())
    evicted = sum(r["old_capacity_cut"] for r in events)
    return dict(first_candidates=first["qualified"], first_without_hr=unobserved,
                old_capacity_cut=evicted, events=[r["step"] for r in events])


def admit():
    check_inputs()
    u10 = read(REFERENCE/"records/U10.json")
    assert u10["arm"] == "B6" and u10["matched_draws"] == u10["B2_matched_draws"] == 10000
    assert u10["extensions"]["cuda_s"] >= 600 and u10["extensions"]["replayed"] == 11
    assert u10["hardware"]["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    direct = read(REFERENCE.parent/"s1_vehicle_timing_20261229/early/b6_compare_10.json")
    manifest = read(U/"score/U10/manifest.json")
    assert manifest["views"] == 117 and manifest["optimizer_updates"] == 0
    assert direct["tags"] == ["P10","U10"] and direct["status"] == "PASS"
    assert direct["checkpoints"][1] == u10["checkpoints"]["U10"]["sha"] == manifest["checkpoint"]
    audit = read(HERE/"audit_b6.json")
    assert audit["script_sha256"] == sha(HERE/"audit_b6.py")
    assert audit["formal_10k_observed"] and audit["steps"]["formal"] == 10000
    measured = evidence([leg for leg in audit["legs"] if leg["mode"] == "formal"])
    if not (measured["first_without_hr"] and measured["old_capacity_cut"]):
        raise ValueError("The formal trajectory did not reproduce both failure modes")
    result = dict(reference=manifest["checkpoint"], formal=measured, start_step=1,
                  budget=10000, method="B6-guarded", matched_reference="B6", metrics=direct["metrics"],
                  config=sha(CANDIDATE/"design.json"), evidence=sha(HERE/"audit_b6.json"))
    with (V/"selection_input.json").open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print("FORMAL REFERENCE VERIFIED", measured, flush=True)


if __name__ == "__main__":
    admit()
