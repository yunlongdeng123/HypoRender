"""ReCam launch adapter for the four scene-065 ego comparisons.

Both inputs are from the edited S1 pose at the same exposure. The vendor
lateral parameter MUST remain zero for longitudinal motion. All preparation
and sampling logic is shared with the original window worker.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "single"), str(HERE.parent)]
import window as sampler
from scene import read, save, sha, SHA
from recam_bridge import c, prep, vendor_check, VENDOR_SHA, VAE_SHA
from PIL import Image

CASES = ("slow4","fast4","idm_base","idm_brake")
ROUTE = "scene065_ego_longitudinal_v1"
CHECKS = HERE / "checks"


def configure():
    # Only this dedicated process sees the extended allow-list. No upstream
    # module or previous execution directory on disk is changed.
    sampler.ROUTE = ROUTE
    sampler.CASES = CASES
    sampler.code = lambda: dict(parent=sampler.parent_code(), single=sha(sampler.__file__),
                                ego=sha(__file__), captures=sha(HERE / "gpu_inputs.py"))


def audit():
    import torch
    torch.set_num_threads(1)
    vendor_check()
    deps = c.dependency_identity()
    assert deps["vendor_commit"] == VENDOR_SHA and deps["vae_sha256"] == VAE_SHA
    src = read(CHECKS / "cpu.json")
    assert src["verified"] and src["checkpoint"] == SHA
    plans = {n:sha(CHECKS/(n+".json")) for n in ("profiles","causal")}
    assert src["plans"] == plans
    evidence = {n:sha(CHECKS/(n+".json")) for n in ("profiles","causal","poses","cpu")}
    inputs = [(HERE/"media"/x["file"],x["sha256"]) for x in src["images"]]
    # Stream single images through the true vendor transform in the 2 GiB
    # CPU environment. No 121-frame latent, checkpoint or sampler is loaded.
    for group in ("log_slow4_fast4","replay_brake_idm_base_idm_brake"):
        marker = HERE/"sequence"/group/"complete.json"
        proof = read(marker)
        evidence[group] = sha(marker)
        assert proof["checkpoint"] == SHA
        assert all(proof["binding"][name] == evidence[name] for name in ("profiles","causal","poses"))
        worker = HERE / "cpu_replay.py"
        if group == "log_slow4_fast4" and proof["binding"]["source"] == "8049a7546b98ab370afd2bdf749e33c310708ccdcc0a580f0f39c773326ffaa0":
            worker = HERE / "cpu_replay_speed.py"
        assert proof["binding"]["source"] == sha(worker)
        assert not proof["probe"] and [r["raw"] for r in proof["rows"]] == list(range(199))
        for row in proof["rows"]:
            for key, item in row["outputs"].items():
                if key in CASES:
                    path = HERE/"sequence"/key/("raw%03d.png" % row["raw"])
                    inputs.append((path,item["sha256"]))
    assert len(inputs) == 51+199*4
    trace = {}
    for path,digest in inputs:
        assert sha(path) == digest
        with Image.open(path) as im:
            assert im.size == (480,320) and im.mode == "RGB"
            target = prep.processed(im)
            assert target.size == (832,480) and prep.verify_native(im,target) == 0.
            trace[str(path.relative_to(HERE))] = prep.rgb_sha(target)
    assert len(trace) == len(inputs) and not torch.cuda.is_initialized()
    report = dict(checkpoint=SHA, cases=list(CASES), dependencies=deps,
                  verified=True, code=sampler.code(), evidence=evidence, inputs=len(trace), inputs_sha256=c.object_sha(trace),
                  max_tensor_error=0, input_width=480, input_height=320, output=[832,480],
                  vendor_lateral_offset_m=0., weights_loaded=False, diffusion_calls=0)
    save(CHECKS / "preprocessing.json",report)
    print("CPU preprocessing verified",len(trace),flush=True)


if __name__ == "__main__":
    assert __debug__
    configure()
    if sys.argv[1:] == ["audit"]:
        audit()
    else:
        # The parent queue handles the release, device, cold restore and lock.
        assert sys.argv[1] in ("smoke","restore","formal","verify","prepare")
        assert sys.argv[3] in CASES and sys.argv[4:6] == ["front","native"]
        root = Path(sys.argv[2]).resolve(strict=True)
        binding = read(root/"binding.json")
        entry = read(root/"native"/sys.argv[3]/"front/complete.json")
        assert binding["native"] == entry["pins"] and binding["hardware"] == c.hardware()
        assert sha(__file__) == binding["worker"] and sha(sampler.__file__) == binding["sampler"]
        if sys.argv[1]=="formal":
            gate = read(root / "gate.json")
            assert gate["binding"] == sha(root/"binding.json") and gate["cuda_seconds"] >= 600.
        sampler.main()
