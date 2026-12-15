"""Summarize executed GPU probes and deployed streams, without moving model data."""
from pathlib import Path
import json
from statistics import mean
import time
from tri_a3_audit import require, read, sha, q
from a3_reference import save
from tri_speed_plan import HERE, selection

LOG=HERE/"logs"
WORK=HERE/"gpu_runs/delete_a3_full01/tri_a3_01"


def projections():
    """Read only completed records; keep per-frame processing time separate from wall time."""
    root=WORK/"encoder_test"
    driver=sha(HERE/"tri_qwen_kernel.py")
    require(read(root/"identity.json")["code"]["tri_qwen_kernel.py"]==driver,"Projection script changed")
    report=[]
    for prefix,pattern in [(root,"*/*/encoder_sessions/*/memory.jsonl"),
                           (WORK/"formal","*/encoder_sessions/*/memory.jsonl")]:
        for log in sorted(prefix.glob(pattern)):
            session=log.parent
            cam=session.parents[1].name
            phase=session.parents[2].name
            seen=[]
            for line in log.open():
                if not line.endswith("\n"):
                    break
                r=json.loads(line)
                if r["status"]!="prediction_complete":
                    continue
                rec=Path(r["record"])
                proof=read(rec)
                require(r["camera"]==cam and r["script_sha256"]==driver and r["strategy"]=="half"
                        and r["patches"]==8152 and r["seconds"]==proof["seconds"]
                        and proof["job"]["new_source_binding"]["camera"]==cam
                        and proof["num_steps"]==r["steps"]==40 and r["peak_reserved_gib"]<=27
                        and rec.parents[2]==session.parents[1],"Changed execution or different prediction")
                require((not seen and r.get("reference_check") and min(r["trial_errors"].values())>0)
                        or (seen and r.get("identical_patches")==4096),"Unexpected projection route")
                seen.append(r)
            if not seen:
                continue
            warm=seen[1:]
            report.append(dict(stage=phase,camera=cam,count=len(seen),includes_warmup=True,
                session=str(session.relative_to(WORK)),first_s=seen[0]["seconds"],first_projection_s=seen[0]["projection_s"],
                rejected_mismatches=seen[0]["trial_errors"],fixed_patches=4096,primary_patches=4056,
                warm_s=[r["seconds"] for r in warm],warm_raw=[r["raw"] for r in warm],
                warm_projection_s=[r["projection_s"] for r in warm],peak_gib=max(r["peak_reserved_gib"] for r in seen)))
    return report


def memory_trace(stage,cam):
    out=WORK/stage/cam
    rows=[]
    for trace in sorted(out.glob("sessions/*/memory.jsonl")):
        with trace.open() as fp:
            for line in fp:
                if not line.endswith("\n"):
                    break
                item=json.loads(line)
                record=Path(item["record"])
                if item["status"]!="prediction_complete" or not record.is_file():
                    continue
                doc=read(record)
                if doc["seconds"]!=item["seconds"]:
                    continue
                require(item["camera"]==cam and item["script_sha256"]==sha(HERE/"tri_qwen_resident.py")
                    and record.parent.parent.parent==out and doc["num_steps"]==item["steps"]==40 and
                    item["raw"]==doc["job"]["raw"] and item["peak_reserved_gib"]<=27,"Resident record mismatch")
                rows.append(item)
    if not rows:
        return None
    warm=[i for i in rows if i["cache_hits"]]
    timings={name:mean(i["stages"][name]["seconds"] for i in (warm or rows))
             for name in ("text_encoder_1","vae_input_1","vae_input_2","dit_prefill","dit_cached_steps","vae_decode")}
    return dict(count=len(rows),warm_count=len(warm),mean_s=mean(x["seconds"] for x in rows),
                warm_mean_s=mean(x["seconds"] for x in warm) if warm else None,
                warm_or_first_stage_s=timings,peak_gib=max(x["peak_reserved_gib"] for x in rows),
                fixed_vae_hits=sum(x["cache_hits"] for x in rows),kv_bytes=rows[-1]["kv_released_bytes"])


def active_sampling():
    """Only report a sampler backed by a matching live process and attempt."""
    for path in (HERE/"gpu_runs").glob("*_full*/tri/*/state.json"):
        if (path.parent/"video.json").is_file():
            continue
        state=read(path)
        if state.get("job")!="formal" or state.get("start") not in (0,78):
            continue
        pid=state.get("pid")
        proc=Path("/proc",str(pid),"cmdline")
        log=Path(state["log"])
        if not proc.is_file() or log.parent.parent!=path.parent:
            continue
        try:
            if str(path.parents[2]).encode() not in proc.read_bytes():
                continue
        except FileNotFoundError:
            continue
        start=state["start"]
        folder=log.parent/str(start)/"formal"
        progress=folder/"progress.json"
        if not progress.exists() or (folder/"complete.json").exists():
            continue
        data=read(progress)
        if data.get("status")!="DENOISING" or data.get("steps_total")!=50:
            continue
        attempt=Path(data["attempt"])
        if attempt.parent!=folder/"attempts" or not attempt.name.endswith("_"+str(pid)):
            continue
        return dict(case=path.parents[2].name.split("_full")[0],camera=path.parent.name,
            start=start,steps=data["steps_done"],total=50,observed=data["time"])
    return None


def collect():
    plan=selection(WORK)
    profile=dict(plan=plan["plan_sha256"],created=time.strftime("%F %T %z"),hardware=read(LOG/"tri_matrix01/status.json")["identity"],
                 native_checkpoint=q.SHA,independent_windows=[(0,120),(78,198)],training_updates=0,
                 shared_partial_windows=0,stages={},qwen={},recam_windows=[],probes={})
    for name in ("cache","batch"):
        marker=WORK/(name+"_probe.json")
        if marker.exists():
            item=read(marker)
            require(item["plan"]==plan["plan_sha256"] and sha(item["log"])==item["log_sha256"],"Probe log")
            profile["probes"][name]=dict(seconds=item["wall_s"],returncode=item["returncode"],log_sha256=item["log_sha256"])
    batch=LOG/"tri_batch_bench01.json"
    if batch.exists():
        b=read(batch)
        require(b["script_sha256"]==plan["scripts"]["tri_batch_bench.py"] and b["measured_steps"]==1,"Batch mismatch")
        profile["stages"]["batch"]=dict(sha256=sha(batch),status=b["status"],bit_equal=b.get("bit_equal"),
                speedup=b.get("speedup"),seconds={k:v.get("cuda_s") for k,v in b["variants"].items()})
    passed=LOG/"tri_cache01/passed.json"
    if passed.exists():
        a=read(passed)
        require(a["verified"] and a["inference_cuda_s"]>=600 and
                a["engine"]["cache"]==plan["scripts"]["tri_gpu_cache.py"],"Cache gate")
        profile["stages"]["cache"]=dict(sha256=sha(passed),steps=a["steps"],verified=True,
                cuda_s=a["inference_cuda_s"],relative_time=a["reference_relative_time"],checks=a["checks"])
    for cam in ("front","front_right"):
        data={}
        for stage in ("smoke","formal"):
            data[stage]=memory_trace(stage,cam)
        gate=WORK/"gate.json"
        if gate.exists():
            from tri_qwen_speed import allowed
            doc=read(gate)
            data["gate_sha256"]=sha(gate)
            data["resident_approved"]=allowed(WORK,cam)
            data["cold_s"]=[x["prediction"]["seconds"] for x in doc["calls"]
                            if x["stage"]=="cold" and x["camera"]==cam][0]
            data["cold_matches"]=doc["cold_matches"]
        completed=[]
        for rec in (WORK/"formal"/cam).glob("predictions/*/static.json"):
            item=read(rec)
            if item["status"]=="prediction_complete":
                require(item["num_steps"]==40 and item["job"]["new_source_binding"]["camera"]==cam,
                        "Wrong production trace")
                completed.append(item["seconds"])
        if completed:
            data["formal_predictions"]=len(completed)
            data["recorded_prediction_s"]=sum(completed)
        profile["qwen"][cam]=data
    for key in ("text_benchmark","encoder_test"):
        base=WORK/key
        if not (base/"identity.json").exists():
            continue
        ready=base/"pass.json"
        runs=[]
        for p in sorted(base.glob("*/*/*_sessions/*/verified.json")):
            z=read(p)
            require(z["stage"] in ("test","smoke","cold") and
                    z["count"]==len(z["outputs"]) and sha(p.parent/"memory.jsonl")==z["trace_sha256"],
                    "Changed encoder timing")
            runs.append({f:z[f] for f in ("stage","camera","count","wall_s","peak_gib","trace_sha256")})
        section=dict(identity=read(base/"identity.json"),trials=runs,passed=ready.exists(),
                     records=sum(x["count"] for x in runs),total_trial_s=sum(x["wall_s"] for x in runs))
        if ready.exists():
            doc=read(ready)
            require(doc["verified"] and doc["cold"]==4 and doc["matched"]==10,"Missing new replay checks")
            section.update(gate_sha256=sha(ready),cold_matches=doc["cold"])
        if key=="encoder_test":
            section["projection_runs"]=projections()
            stamps=dict(read(WORK/"text_benchmark/profile/profile/stages.json"))
            section["profiled_patch_embed_s"]=stamps["model.visual.patch_embed.end"]-stamps["model.visual.patch_embed.start"]
        for cam in ("front","front_right"):
            final=base/(cam+".json")
            if final.exists():
                item=read(final)
                section[cam]=dict(count=item["count"],wall_s=item["wall_s"],sha256=sha(final))
        profile["stages"][key]=section
    for path in sorted((HERE/"gpu_runs").glob("*_full*/tri/*/stream.json")):
        s=read(path)
        if path.parents[2]!=Path(s["root"]):
            require(path.parents[2].name=="delete_a3_full02" and s["camera"] in ("front","front_left")
                    and path.samefile(WORK.parent/"tri"/s["camera"]/"stream.json"),"Unexpected mirrored run")
            continue
        for w in s["windows"]:
            if w.get("execution"):
                profile["recam_windows"].append(dict(case=s["case"],camera=s["camera"],start=w["start"],
                    stream_sha256=sha(path),cuda_s=w["cuda_s"],peak_bytes=w["peak_bytes"],execution=w["execution"]))
    profile["sampling"]=active_sampling()
    return profile


if __name__=="__main__":
    result=collect()
    save(LOG/"tri_speed_receipt.json",result)
    print(json.dumps(result,allow_nan=False))
