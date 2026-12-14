"""Select an exact Qwen memory placement per camera. No model or prompt changes."""
import json
import os
from pathlib import Path
import subprocess
import time

from tri_a3_audit import c, q, read, require, sha
from a3_reference import gpu_queue, save

DRIVER = Path(__file__).resolve().with_name("tri_qwen_resident.py")


def invoke(out, count, session):
    runtime = q.J/"S1_qwen_probe_20261201"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [q.CODE, runtime/"compat", runtime/"runtime"])),
               HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               TRI_RESIDENT_LOG=str(session/"memory.jsonl"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd = [str(q.QPY), "-Bu", str(DRIVER), "--run", str(out), "--group", "C", "--limit", str(count),
           "--model", str(q.MODEL), "--model-receipt", str(q.MODEL/"download_receipt_20261201.json"),
           "--cap-gib", "27"]
    save(session/"start.json",dict(q.verify_model(False),command=cmd,driver_sha256=sha(DRIVER),
                                   prepared_sha256=sha(out/"prepared.json")))
    subprocess.run(cmd+["--dry-run"],cwd=out,env=env,check=True)
    subprocess.run(cmd,cwd=out,env=env,check=True)
    save(session/"end.json",dict(exit_code=0,dry_run_sha256=sha(out/"checks/C_dry_run.json"),
                                 profile_sha256=sha(session/"memory.jsonl")))


def allowed(work, cam):
    """Formal stage also needs the independently verified, nonresident cold replay."""
    path = work/"smoke"/cam/"residency.json"
    if not path.is_file() or (work/"formal"/cam/"disable_residency.json").exists():
        return False
    rec = read(path)
    gate = read(work/"gate.json")
    require(gate["verified"] and gate["cold_matches"]==2 and gate["seconds"]>=600, "Missing cold replay")
    cold=[x["prediction"]["seconds"] for x in gate["calls"] if x["camera"]==cam and x["stage"]=="cold"]
    return rec["ok"] and len(cold)==1 and rec["warm_seconds"] < cold[0] and rec["driver_sha256"]==sha(DRIVER) and all(
        item["prediction"]["rgb_sha256"]==rec["rgb"][str(item["raw"])]
        for item in gate["calls"] if item["camera"]==cam)


def launch(out, count, before, manifest, proof):
    work, stage, cam = out.parent.parent, out.parent.name, out.name
    require(stage in ("formal","smoke","cold") and cam in ("front","front_right"),"Bad stage")
    trial = stage=="smoke" and not before and count==len(manifest["jobs"])
    resident = trial or (stage=="formal" and allowed(work,cam))
    with (q.R/"queue/gpu.lock").open("rb") as lease:
        gpu_queue.lock(lease)
        device = gpu_queue.device(idle=True)
        save(out/"hardware"/f"{time.time_ns()}.json",device)
        if not resident:
            c.launch(out,count,False)
            return
        session=out/"sessions"/str(time.time_ns())
        try:
            invoke(out,count,session)
            if trial:
                anchors={r["raw"]:r["prediction_rgb"] for r in read(work/"audit.json")["results"] if r["camera"]==cam}
                result=c.inventory(out,manifest,proof)
                rgb={j["raw"]:result[j["window"]]["rgb_sha256"] for j in manifest["jobs"]}
                require(all(anchors[i]==digest for i,digest in rgb.items()),"Resident RGB differs from reference")
                require(all(0<r["peak_reserved_gib"]<=27 and r["steps"]==40 for r in result.values()),
                        "Resident peak or steps")
                trace=[json.loads(x) for x in (session/"memory.jsonl").read_text().splitlines()]
                require([t["raw"] for t in trace]==[j["raw"] for j in manifest["jobs"]] and
                        all(t["status"]=="prediction_complete" and t["steps"]==t["transformer_forwards"]==40
                            and t["script_sha256"]==sha(DRIVER) and t["vae_inputs"]==2 and t["camera"]==cam
                            and t["cache_hits"]==int(i>0) for i,t in enumerate(trace)), "Incomplete memory trace")
                save(out/"residency.json",dict(ok=True,driver_sha256=sha(DRIVER),rgb=rgb,session=str(session),
                     warm_seconds=trace[-1]["seconds"],profile_sha256=sha(session/"memory.jsonl")))
            return
        except Exception as error:
            # Keep the failed attempt. Do not discard already committed production rows.
            print("RESIDENT FALLBACK",stage,cam,repr(error),flush=True)
            save(session/"failure.json",dict(error=repr(error),stage=stage))
            save(out/("residency.json" if trial else "disable_residency.json"),
                 dict(ok=False,session=str(session),driver_sha256=sha(DRIVER)))
            for j in manifest["jobs"]:
                if j["window"] in before:
                    continue
                file=out/j["output"]
                if not trial and file.is_file() and file.with_suffix(".json").is_file():
                    c.prediction(out,manifest,j)
                    continue
                for path in (file,file.with_suffix(".json")):
                    if path.exists():
                        dest=session/"unaccepted"/path.relative_to(out)
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        require(not dest.exists(),"Unaccepted file already retained")
                        path.rename(dest)
            done=c.inventory(out,manifest,proof)
            remaining=count-(len(done)-len(before))
            require(0<=remaining<=count and all(done.get(k)==v for k,v in before.items()),"Bad recovery")
            if remaining:
                require(gpu_queue.device(idle=True)==device,"Changed hardware")
                c.launch(out,remaining,False)
