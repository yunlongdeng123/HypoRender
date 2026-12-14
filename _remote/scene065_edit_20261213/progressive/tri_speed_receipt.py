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
        for rec in (WORK/"formal"/cam).glob("predictions/*/static.json"):
            if read(rec)["status"]=="prediction_complete":
                data["formal_predictions"]=data.get("formal_predictions",0)+1
        profile["qwen"][cam]=data
    for path in sorted((HERE/"gpu_runs").glob("*_full*/tri/*/stream.json")):
        s=read(path)
        for w in s["windows"]:
            if w.get("execution"):
                profile["recam_windows"].append(dict(case=s["case"],camera=s["camera"],start=w["start"],
                    stream_sha256=sha(path),cuda_s=w["cuda_s"],peak_bytes=w["peak_bytes"],execution=w["execution"]))
    return profile


if __name__=="__main__":
    result=collect()
    save(LOG/"tri_speed_receipt.json",result)
    print(json.dumps(result,allow_nan=False))
