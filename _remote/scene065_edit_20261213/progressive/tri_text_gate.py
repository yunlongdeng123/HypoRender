"""Test staged text encoding, then populate the original, immutable formal inputs."""
import json
import time
import sys
from pathlib import Path

import tri_a3 as flow
import tri_qwen_speed as speed
from tri_a3 import c, q, ref, save, read, sha, require, gpu_queue
from tri_speed_plan import HERE, selection


def inputs(work,stage,cam):
    formal=work/"formal"/cam
    if stage=="formal":
        return formal
    out=work/"text_benchmark"/stage/cam
    meta=read(formal/"manifest.json")
    ids=[70,80,90] if stage=="test" else [70,90]
    jobs=[j for j in meta["jobs"] if j["raw"] in ids]
    require([j["raw"] for j in jobs]==ids,"Missing anchor")
    for j in jobs:
        flow.copy_once(formal/j["primary"],out/j["primary"],True)
    flow.copy_once(formal/"fixed_road.png",out/"fixed_road.png",True)
    save(out/"manifest.json",dict(meta,jobs=jobs))
    save(out/"prepared.json",dict(manifest_sha256=sha(out/"manifest.json"),imports={},
         formal_sha256=sha(formal/"prepared.json"),camera=cam,stage=stage))
    return out


def run(work,stage,cam,pin,table,audit):
    out=inputs(work,stage,cam)
    proof=read(out/"prepared.json")
    manifest=read(out/"manifest.json")
    require(proof["manifest_sha256"]==sha(out/"manifest.json")
         and not c.inventory(out,manifest,proof) and pin["driver"]==sha(speed.DRIVER)
         and pin["base"]==sha(work/"prepared.json") and pin["engine"]==sha(__file__)
         and pin["original_gate"]==sha(work/"gate.json") and selection(work),"Unexpected input state")
    if stage=="formal":
        gate=read(work/"text_benchmark/pass.json")
        require(gate["identity"]==pin and gate["verified"] and gate["inference_s"]>=600
                and sha(out/"prepared.json")==read(work/"prepared.json")["formal/"+cam],"Stale text gate")
    start=time.monotonic()
    session=out/"text_sessions"/str(time.time_ns())
    count=len(manifest["jobs"])
    print("TEXT START",stage,cam,count,time.strftime("%F %T"),flush=True)
    with (q.R/"queue/gpu.lock").open("rb") as lease:
        gpu_queue.lock(lease)
        hardware=gpu_queue.device(idle=True)
        require(hardware==pin["hardware"],"Changed GPU")
        save(out/"hardware"/f"{time.time_ns()}.json",hardware)
        save(session/"identity.json",pin)
        speed.invoke(out,count,session)
    done=c.inventory(out,manifest,proof)
    rows=[json.loads(row) for row in (session/"memory.jsonl").read_text().splitlines()]
    pre=[json.loads(row) for row in (session/"prefill.jsonl").read_text().splitlines()]
    require(len(done)==len(rows)==len(pre)==count,"Incomplete prediction")
    elapsed=0.
    peak=0.
    totals=[]
    for job,r,t in zip(manifest["jobs"],rows,pre):
        i=job["raw"]
        pred=done[job["window"]]
        require(r["status"]=="prediction_complete" and t["status"]=="prefilled" and t["rng_unchanged"]
                and r["raw"]==t["raw"]==i and r["camera"]==cam==t["camera"]
                and pred["steps"]==r["steps"]==r["transformer_forwards"]==40
                and pred["seconds"]==r["seconds"] and r["prefill_hits"]==1
                and t["seconds"]==r["prefill_seconds"] and r["script_sha256"]==pin["driver"]
                and r["resident_sha256"]==pin["resident"],"Unbound prefill")
        elapsed+=r["seconds"]+t["encoder_seconds"]
        peak=max(peak,r["peak_reserved_gib"],t["peak_reserved_gib"])
        require(0<peak<=27,"Memory limit")
        if stage!="formal":
            # Includes the six historical fixed-reference RGBs and protected-pixel tests.
            edited,_=flow.render_one(work,cam,table[cam][i],out,job,audit)
            total=dict(raw=i,prediction=pred["rgb_sha256"],composite=q.pixel_sha(edited))
            require(any(a["camera"]==cam and a["raw"]==i and
                        a["prediction_rgb"]==total["prediction"] for a in audit["results"]),"Unexpected RGB")
            totals.append(total)
    meta=dict(camera=cam,stage=stage,session=str(session),count=count,seconds=elapsed,
              wall_s=time.monotonic()-start,peak_gib=peak,outputs=totals,
              prefill_s=sum(r["prefill_seconds"] for r in rows),predict_s=sum(r["seconds"] for r in rows),
              transfer_s=sum(r["prefill_load_seconds"]+r["prefill_unload_seconds"] for r in rows),
              trace_sha256=sha(session/"memory.jsonl"),pre_sha256=sha(session/"prefill.jsonl"))
    save(session/"verified.json",meta)
    print("TEXT END",stage,cam,round(elapsed,2),round(meta["wall_s"],2),flush=True)
    return meta


def main(work):
    base=work/"text_benchmark"
    gate=read(work/"gate.json")
    require(gate["verified"] and gate["seconds"]>=600 and gate["cold_matches"]==2,"Unapproved baseline")
    speed.DRIVER=HERE/"tri_qwen_prefill.py"
    pin=dict(driver=sha(speed.DRIVER),resident=sha(HERE/"tri_qwen_resident.py"),
             original_gate=sha(work/"gate.json"),base=sha(work/"prepared.json"),
             engine=sha(__file__),hardware=gpu_queue.device(idle=True))
    require(pin["driver"]==read(base/"approved.json")["driver"] and
            pin["resident"]==selection(work)["scripts"]["tri_qwen_resident.py"],"Unapproved code")
    save(base/"identity.json",pin)
    _,table,_=flow.check.inputs(work.parent)
    audit=read(work/"audit.json")
    records=[]
    for stage in ("test","cold"):
        for cam in flow.CAMERAS:
            line=run(work,stage,cam,pin,table,audit)
            if stage=="cold":
                original=next(x for x in records if x["camera"]==cam)
                require(line["outputs"]==[original["outputs"][0],original["outputs"][-1]],"Cold replay drift")
            records.append(line)
    secs=sum(x["seconds"] for x in records)
    wall=sum(x["wall_s"] for x in records)
    require(secs>=600 and wall/10 < gate["seconds"]/6 and pin["engine"]==sha(__file__),"No verified saving")
    doc=dict(identity=pin,verified=True,inference_s=secs,wall_s=wall,original_s=gate["seconds"],
             records=records,matched=10,cold=4,training_updates=0)
    save(base/"pass.json",doc)
    print("PREFILL PASSED",round(secs,3),round(wall,3),flush=True)
    for cam in flow.CAMERAS:
        meta=run(work,"formal",cam,pin,table,audit)
        save(base/(cam+".json"),meta)


if __name__=="__main__":
    path=Path(sys.argv[1]).resolve(strict=True)
    require(path==HERE/"gpu_runs/delete_a3_full01/tri_a3_01","Wrong job")
    with (path/"batch.lock").open("a") as lock:
        gpu_queue.lock(lock)
        main(path)
