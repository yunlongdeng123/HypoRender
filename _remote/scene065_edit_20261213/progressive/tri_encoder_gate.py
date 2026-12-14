"""Exact replay gate for one measured Qwen encoder optimization.

Reuse the original input manifests, immutable model and calibration. Each
test is in its own directory. Rejoin the original queue after evaluation.
"""
from pathlib import Path
import sys
import time
import json
from tri_text_gate import speed, flow, q, gpu_queue, sha, read, save, require, c, HERE, selection


def trial(work, cam, stage, table, audit, pin):
    source=work/"formal"/cam
    base=work/"encoder_test"
    if stage=="formal":
        ok=read(base/"pass.json")
        require(ok["pin"]==pin and ok["cold"]==4 and ok["compute_s"]>=600
                and ok["verified"] and sha(source/"prepared.json")==read(work/"prepared.json")["formal/"+cam],
                "Unverified production gate")
        out=source
    else:
        out=base/stage/cam
        jobs=read(source/"manifest.json")
        ids=[70,80,90] if stage=="smoke" else [70,90]
        jobs["jobs"]=[j for j in jobs["jobs"] if j["raw"] in ids]
        require([j["raw"] for j in jobs["jobs"]]==ids,"Anchor missing")
        for j in jobs["jobs"]:
            flow.copy_once(source/j["primary"],out/j["primary"],True)
        flow.copy_once(source/"fixed_road.png",out/"fixed_road.png",True)
        save(out/"manifest.json",jobs)
        save(out/"prepared.json",dict(imports={},manifest_sha256=sha(out/"manifest.json"),
             source=sha(source/"prepared.json"),camera=cam,stage=stage))
    m=read(out/"manifest.json")
    p=read(out/"prepared.json")
    require(not c.inventory(out,m,p) and p["manifest_sha256"]==sha(out/"manifest.json")
            and all(sha(HERE/n)==v for n,v in pin["code"].items()) and selection(work)
            and pin["original"]==sha(work/"gate.json"),"Engine or input changed")
    start=time.monotonic()
    session=out/"encoder_sessions"/str(time.time_ns())
    count=len(m["jobs"])
    print("ENCODER START",stage,cam,count,time.strftime("%F %T"),flush=True)
    with (q.R/"queue/gpu.lock").open("rb") as lease:
        gpu_queue.lock(lease)
        hardware=gpu_queue.device(idle=True)
        require(hardware==pin["hardware"],"Changed GPU")
        save(out/"hardware"/f"{time.time_ns()}.json",hardware)
        save(session/"identity.json",pin)
        speed.invoke(out,count,session)
    elapsed=time.monotonic()-start
    done=c.inventory(out,m,p)
    trace=[json.loads(r) for r in (session/"memory.jsonl").read_text().splitlines()]
    require(len(done)==len(trace)==count,"Missing sample")
    totals=[]
    compute=0.
    peak=0.
    for j,z in zip(m["jobs"],trace):
        i=j["raw"]
        row=done[j["window"]]
        require(z["camera"]==cam and z["raw"]==i and z["status"]=="prediction_complete" and
                row["steps"]==z["steps"]==z["transformer_forwards"]==40 and z["seconds"]==row["seconds"]
                and z["script_sha256"]==pin["code"][pin["driver"]]
                and row["peak_reserved_gib"]==z["peak_reserved_gib"],"Bad timing or sampling")
        peak=max(peak,z["peak_reserved_gib"],z.get("prefill_peak_reserved_gib",0))
        require(0<peak<=27,"Bad allocator peak")
        # An overlapping encoder runs inside the previous prediction's interval.
        extra=z.get("prefill_seconds",0) if "prefill_load_seconds" in z else 0.
        compute+=z["seconds"]+extra
        if stage!="formal":
            edited,_=flow.render_one(work,cam,table[cam][i],out,j,audit)
            require(any(x["camera"]==cam and x["raw"]==i and
                    x["prediction_rgb"]==row["rgb_sha256"] for x in audit["results"]),"RGB drift")
            totals.append(dict(raw=i,prediction=row["rgb_sha256"],composite=q.pixel_sha(edited)))
    report=dict(camera=cam,stage=stage,wall_s=elapsed,count=count,compute_s=compute,outputs=totals,
                peak_gib=peak,trace_sha256=sha(session/"memory.jsonl"),session=str(session))
    save(session/"verified.json",report)
    print("ENCODER END",stage,cam,round(compute,2),round(elapsed,2),flush=True)
    return report


def main(work):
    base=work/"encoder_test"
    base.mkdir()
    request=read(work/"text_benchmark/next.json")
    name=request["driver"]
    require(name in ("tri_qwen_overlap.py","tri_qwen_kernel.py"),"Unsupported driver")
    speed.DRIVER=HERE/name
    gate=read(work/"gate.json")
    pin=dict(driver=name,code={k:sha(HERE/k) for k in (name,"tri_encoder_gate.py","tri_qwen_resident.py",
             "tri_qwen_prefill.py","tri_qwen_speed.py")},hardware=gpu_queue.device(idle=True),
             original=sha(work/"gate.json"),prepared=sha(work/"prepared.json"))
    require(pin["code"]["tri_encoder_gate.py"]==request["sha256"] and
            pin["code"][name]==request["driver_sha256"] and gate["verified"] and gate["seconds"]>=600
            and gate["cold_matches"]==2,"Bad starting state")
    save(base/"identity.json",pin)
    _,table,_=flow.check.inputs(work.parent)
    audit=read(work/"audit.json")
    records=[]
    limit=min(read(work/"smoke"/cam/"residency.json")["warm_seconds"] for cam in flow.CAMERAS)
    for stage in ("smoke","cold"):
        for cam in flow.CAMERAS:
            row=trial(work,cam,stage,table,audit,pin)
            if stage=="smoke":
                require(row["wall_s"]/row["count"]<limit,"Slower than approved resident path")
            if stage=="cold":
                prior=next(x for x in records if x["camera"]==cam)
                require(row["outputs"]==[prior["outputs"][0],prior["outputs"][-1]],"Cold replay drift")
            records.append(row)
    compute=sum(x["compute_s"] for x in records)
    wall=sum(x["wall_s"] for x in records)
    require(compute>=600 and wall<10*limit,"Insufficient real smoke time or no throughput gain")
    save(base/"pass.json",dict(verified=True,records=records,pin=pin,cold=4,matched=10,
         compute_s=compute,wall_s=wall,original_warm_s=limit,training_updates=0))
    for cam in flow.CAMERAS:
        row=trial(work,cam,"formal",table,audit,pin)
        save(base/(cam+".json"),row)


if __name__=="__main__":
    work=Path(sys.argv[1]).resolve(strict=True)
    require(work==HERE/"gpu_runs/delete_a3_full01/tri_a3_01","Wrong job")
    parked=work/"text_benchmark/parked.json"
    if parked.exists():
        # The original job retains the exclusive batch lock throughout this
        # handoff. Its coordinator resumes it only after this child exits.
        from tri_qwen_slot import process
        ticket=read(parked)
        pid=ticket["pid"]
        fields,cmd=process(pid)
        proc=Path("/proc",str(pid))
        require(fields[21]==ticket["start"] and fields[2]=="T" and int(fields[3])==ticket["parent"]
                and cmd[2:4]==[b"tri_a3.py",b"infer"] and not (proc/"task"/str(pid)/"children").read_text().strip()
                and any(f.resolve()==work/"batch.lock" and "FLOCK" in (proc/"fdinfo"/f.name).read_text()
                        for f in (proc/"fd").iterdir()),"Missing exclusive job handoff")
        main(work)
    else:
        with (work/"batch.lock").open("a") as file:
            gpu_queue.lock(file)
            main(work)
