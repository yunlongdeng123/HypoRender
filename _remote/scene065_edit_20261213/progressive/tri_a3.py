"""Paired source preparation for scene-065 a3, before ReCam.

Use the drivingeditor interpreter, one stage per process. Do not hold gpu.lock.

 python -Bu tri_a3.py audit    gpu_runs/delete_a3_full01
 python -Bu tri_a3.py prepare  gpu_runs/delete_a3_full01
 python -Bu tri_a3.py smoke    gpu_runs/delete_a3_full01
 python -Bu tri_a3.py infer    gpu_runs/delete_a3_full01 [--limit N]
 python -Bu tri_a3.py compose  gpu_runs/delete_a3_full01
 python -Bu tri_a3.py verify   gpu_runs/delete_a3_full01

Repeat the same stage to resume. Existing capture and sparse probe files are
read-only. The six earlier Qwen predictions are independent regression checks.
Smoke and formal outputs are separate. No training or power actions.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import time

import numpy as np
from PIL import Image

import tri_a3_audit as check
import tri_a3_edge as edge
import tri_a3_handoff as handoff
import tri_speed_plan as speed
from tri_a3_audit import (ref, CASE, CAMERAS, adapter, c, q, read, require, sha, pixels, rgb8,
                          s, capture, surface)
from a3_reference import gpu_queue, save


SMOKE = {"front":[70,90], "front_right":[70,90]}
COLD = {"front":[70], "front_right":[90]}
MIN_SECONDS = 600
IDENTITY = ("base.png","native.png","base_owner.png","owner.png")


def immutable(path, doc, write):
    if write and not path.exists():
        save(path,doc)
    require(read(path)==doc, "Changed or stale receipt: "+str(path))


def copy_once(src, dest, write):
    if write and not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix(".part")
        shutil.copyfile(src,tmp)
        tmp.replace(dest)
    require(sha(dest)==sha(src), "Copy does not match source: "+str(dest))


def code():
    modules = (__file__, check.__file__, surface.__file__, edge.__file__, handoff.__file__, check.a3_pair.__file__,
               check.a3_sequence.__file__, capture.__file__, s.__file__, adapter.__file__,
               ref.__file__, c.__file__, q.__file__, q.HERE/"qwen_surface.py",
               Path(__file__).with_name("line_audit.py"),check.prep.__file__)
    return {Path(p).name:sha(p) for p in modules}


def hardware():
    return dict(container=Path("/proc/1/stat").read_text().split()[21],
                gpu=gpu_queue.device(idle=True))


def supplement(engine, original, entry, row, cam):
    """Replay the exact physical exposure with the independent static layer on."""
    view = engine.render(row["raw"], s.CAM.index(cam), delete="a3", layers=True)
    require(view["checkpoint"]==s.MODEL and view["timestamp"]==row["exposure"]
            and np.array_equal(view["K"],row["K"]) and np.array_equal(view["T_map_camera"],row["camera"])
            and np.array_equal(view["owner"],pixels(original/"owner.png","L"))
            and np.array_equal(view["rgb"],pixels(original/"native.png","RGB"))
            and 0<=view["closure_error"]<1.e-5, "35K replay drift "+str(original))
    entry.mkdir(parents=True, exist_ok=True)
    files = dict(row["files"])
    for key in IDENTITY:
        copy_once(original/key, entry/key, True)
    files["static.png"] = capture.png(entry/"static.png",rgb8(view["static_rgb"]))
    path = entry/"layers.npz"
    if not path.exists():
        tmp = entry/"layers.part.npz"
        np.savez_compressed(tmp, **{key:view[key] for key in capture.STATIC})
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as z:
        require(all(np.array_equal(z[key],view[key]) and np.isfinite(z[key]).all()
                    for key in capture.STATIC), "Invalid supplement "+str(entry))
    files["layers.npz"] = sha(path)
    extra = dict(row,files=files,closure=float(view["closure_error"]))
    edge.validated(entry,extra,cam)
    immutable(entry/"receipt.json",extra,True)


def source_entry(work, cam, row):
    name = c.key(row["raw"])
    original = work.parent/"native"/CASE/cam/name
    if "layers.npz" in row["files"] or not edge.requested(cam,row):
        return original,row
    entry = work/"layers"/cam/name
    saved = read(entry/"receipt.json")
    require(dict(saved,files=row["files"],closure=row["closure"])==row
            and set(saved["files"])==set(IDENTITY)|{"layers.npz","static.png"}
            and all(saved["files"][key]==row["files"][key] for key in IDENTITY)
            and all(sha(entry/key)==v for key,v in saved["files"].items()),
            "Mismatched supplementary render: "+str(entry))
    return entry,saved


def ensure_layers(work, table):
    missing = [(cam,r) for cam in CAMERAS for r in table[cam]
               if edge.requested(cam,r) and "layers.npz" not in r["files"]
               and not (work/"layers"/cam/c.key(r["raw"])/"receipt.json").exists()]
    if not missing:
        return
    require(shutil.disk_usage(work).free>8<<30,"Insufficient free space for the a3 batch")
    with (q.R/"queue/gpu.lock").open("rb") as lock:
        gpu_queue.lock(lock)
        save(work/"render"/f"{time.time_ns()}.json",dict(hardware=hardware(),todo=len(missing)))
        engine = adapter.Adapter()
        for index,(cam,row) in enumerate(missing):
            name = c.key(row["raw"])
            supplement(engine,work.parent/"native"/CASE/cam/name,work/"layers"/cam/name,row,cam)
            if (index+1)%10==0 or index+1==len(missing):
                print("a3 static",index+1,len(missing),cam,name,flush=True)


def template():
    prior, _, photo = q.recipe()
    selected = [j for j in prior["jobs"] if j["layer"]=="static"]
    require(len(selected)==199 and sorted(j["raw"] for j in selected)==list(range(199))
            and all(j["group"]=="C" and not j["bypass"] for j in selected)
            and q.SHA==s.MODEL and prior["seed"]==42 and prior["num_inference_steps"]==40
            and sha(photo)==q.FIXED, "Expected the original 199 static C jobs")
    base = {k:deepcopy(prior[k]) for k in c.OPTIONS}
    base.update(checkpoint_sha256=q.SHA,history_disabled=True,compose_after_prediction=False,
                references={"static":"fixed_road.png"})
    return base, {j["raw"]:j for j in selected}, photo


def primary(out, cam, entry, row, template_job, write):
    raw = row["raw"]
    name = c.key(raw)
    _, layers = edge.validated(entry,row,cam)
    require(layers is not None,"Missing independent layer")
    static = rgb8(layers["static_rgb"])
    image = np.asarray(Image.fromarray(static).resize((1536,1024),q.RESIZE))
    path = out/"assets"/name/"static_model.png"
    if write:
        capture.png(path,image)
    with Image.open(path) as stored:
        require(stored.mode=="RGB" and np.array_equal(np.asarray(stored),image),"Stale primary "+name)
    job = deepcopy(template_job)
    job.update(window=name,primary=path.relative_to(out).as_posix(),
               output=f"predictions/{name}/static.png",bypass=None,
               new_source_binding=dict(case=CASE,camera=cam,raw=raw,timestamp=row["exposure"],
                  checkpoint_sha256=q.SHA,static_rgb_sha256=q.pixel_sha(static),primary_sha256=sha(path),
                  primary_rgb_sha256=q.pixel_sha(image),fixed_reference_sha256=q.FIXED,
                  native_layers_sha256=row["files"]["layers.npz"],receipt_sha256=sha(entry/"receipt.json")))
    return job


def prepare(work, table, audit, write):
    """Bind both views, point-in-time native sources, and primary pixels."""
    base, jobs, photo = template()
    counts = edge.counts(table)
    metadata = dict(method="qwen",case=CASE,checkpoint=s.MODEL,fixed_reference=q.FIXED,
                    native_sha256=audit["native_sha256"],model=q.verify_model(False),
                    original_manifest=q.FROZEN,code=code(),counts=counts)
    plan=speed.selection(work)
    if plan:
        metadata["engineering"]=plan
    require(audit["verified"],"Historical visible C replay or surface check failed")
    immutable(work/"audit.json", audit, write)
    immutable(work/"binding.json", metadata, write)
    if write:
        ensure_layers(work,table)
    manifests = {}
    for cam in CAMERAS:
        out = work/"formal"/cam
        planned = []
        for row in table[cam]:
            if edge.requested(cam,row):
                entry,actual = source_entry(work,cam,row)
                job = primary(out,cam,entry,actual,jobs[row["raw"]],write)
                planned.append(job)
        require(len(planned)==counts[cam]["qwen"],"Changed a3 visibility")
        for stage,ids in (("formal",None),("smoke",SMOKE[cam]),("cold",COLD[cam])):
            dest = work/stage/cam
            subset = [job for job in planned if ids is None or job["raw"] in ids]
            if ids is not None:
                require([j["raw"] for j in subset]==ids,"Invalid smoke coverage")
                for j in subset:
                    copy_once(out/j["primary"],dest/j["primary"],write)
            copy_once(photo,dest/"fixed_road.png",write)
            m = dict(base,jobs=subset)
            immutable(dest/"manifest.json",m,write)
            proof = dict(camera=cam,stage=stage,imports={},manifest_sha256=sha(dest/"manifest.json"),
                         audit_sha256=sha(work/"audit.json"), binding_sha256=sha(work/"binding.json"),
                         native_sha256=sha(work.parent/"native"/CASE/cam/"complete.json"))
            immutable(dest/"prepared.json",proof,write)
            manifests[stage+"/"+cam]=sha(dest/"prepared.json")
    immutable(work/"prepared.json",manifests,write)
    return manifests

def recover_interrupted(out, manifest, checkpoint):
    """Move an uncommitted single-file fragment aside; never modify committed data."""
    for job in manifest["jobs"]:
        path = out/job["output"]
        present = [p for p in (path,path.with_suffix(".json")) if p.exists()]
        if len(present)==1:
            name = job["window"]
            require(name not in checkpoint,"Committed prediction lost a file: "+name)
            dest = out/"interrupted"/str(time.time_ns())/name
            dest.mkdir(parents=True,exist_ok=False)
            present[0].rename(dest/present[0].name)


def sample(out, limit=None, write=False):
    """Verify previous records and resume only new jobs under the shared lock."""
    manifest = read(out/"manifest.json")
    proof = read(out/"prepared.json")
    pin = sha(out/"prepared.json")
    ledger = out/"predictions.json"
    prev = read(ledger) if ledger.is_file() else dict(prepared_sha256=pin,completed={})
    require(prev["prepared_sha256"]==pin and proof["manifest_sha256"]==sha(out/"manifest.json"),
            "Prediction provenance mismatch")
    if write:
        recover_interrupted(out,manifest,prev["completed"])
    before = c.inventory(out,manifest,proof)
    require(all(before.get(k)==v for k,v in prev["completed"].items()),"Committed prediction changed")
    todo = len(manifest["jobs"])-len(before)
    count = min(limit,todo) if limit is not None else todo
    if write and count:
        if speed.selection(out.parent.parent):
            from tri_qwen_speed import launch
            launch(out,count,before,manifest,proof)
        else:
            ref._launch(out,count,False)
        done = c.inventory(out,manifest,proof)
        require(len(done)==len(before)+count and all(done.get(k)==v for k,v in before.items()),
                "Unexpected inference count")
    else:
        done = before
        count = 0
    require(all(r["steps"]==40 and np.isfinite(r["seconds"]) and r["seconds"]>0
                and 0<r["peak_reserved_gib"]<=27 for r in done.values()),"Bad GPU sampling record")
    current = dict(prepared_sha256=pin,completed=done,complete=len(done)==len(manifest["jobs"]))
    if write and prev!=current:
        save(ledger,current)
    require(read(ledger)==current and (write or current["complete"]),"Unverified or incomplete predictions")
    return done, count


def render_one(work, cam, original, out, job, audit):
    raw = original["raw"]
    entry,row = source_entry(work,cam,original)
    if job is None:
        native,layers = edge.validated(entry,row,cam)
        require(layers is None and (row["changed"] or row["rgb"]==row["base"]), "Missing Qwen repair")
        return native,dict(route="native_no_dominant_a3", native_changed_pixels=row["changed"])
    binding = job["new_source_binding"]
    require(binding["receipt_sha256"]==sha(entry/"receipt.json") and
            binding["native_layers_sha256"]==row["files"]["layers.npz"] and
            binding["primary_sha256"]==sha(out/job["primary"]),"Static source changed")
    image,metrics = edge.composite(entry,row,cam,out,job)
    historical = next((x for x in audit["results"] if x["camera"]==cam and x["raw"]==raw),None)
    if historical:
        require(historical["primary_rgb"]==binding["primary_rgb_sha256"] and
                historical["prediction_rgb"]==q.pixel_sha(q.rgb(out/job["output"])) and
                all(historical[k]==v for k,v in metrics.items()),"Historical C regression")
    return image,dict(route="static_c_visible_road",**metrics)


def write_png(path, image, write):
    if write:
        capture.png(path,image)
    require(np.array_equal(pixels(path,"RGB"),image), "Frame changed "+str(path))
    return sha(path)


def smoke(work, table, audit, write=False, check_live=False):
    start = work/"smoke_start.json"
    if write and not start.exists():
        # Stream all original model file hashes once for this hardware and release.
        save(start,dict(identity=hardware(),prepared_sha256=sha(work/"prepared.json"),
                        model=q.verify_model(True)))
    pin = read(start)
    require(pin["prepared_sha256"]==sha(work/"prepared.json") and pin["model"]==dict(
            q.verify_model(False),contents_rehashed=True),"Wrong smoke binding")
    if write or check_live:
        require(pin["identity"]==hardware(),"Hardware changed after smoke")
    calls = []
    for stage, selection in (("smoke",SMOKE),("cold",COLD)):
        for cam in CAMERAS:
            out = work/stage/cam
            results,_ = sample(out,write=write)
            sources = sorted((out/"hardware").glob("*.json"))
            require(sources and all(read(p)==pin["identity"]["gpu"] for p in sources),
                    "Inconsistent sampling hardware")
            for job in read(out/"manifest.json")["jobs"]:
                raw = job["raw"]
                require(raw in selection[cam], "Wrong smoke camera or raw")
                name = c.key(raw)
                edited,metrics = render_one(work,cam,table[cam][raw],out,job,audit)
                digest = write_png(out/"frames"/(name+".png"),edited,write)
                rec = results[name]
                if stage=="cold":
                    previous, = [v for v in calls if v["raw"]==raw and v["camera"]==cam and v["stage"]=="smoke"]
                    require(previous["prediction"]["rgb_sha256"]==rec["rgb_sha256"]
                            and previous["metrics"]==metrics and previous["sha256"]==digest, "Cold replay mismatch")
                calls.append(dict(stage=stage,camera=cam,raw=raw,sha256=digest,prediction=rec,metrics=metrics))
    seconds = sum(x["prediction"]["seconds"] for x in calls)
    require(seconds>=MIN_SECONDS and len(calls)==6,"Need at least 600 real inference seconds")
    gate = dict(verified=True,training_updates=0,checkpoint=s.MODEL,seconds=seconds,
                start_sha256=sha(start),calls=calls,cold_matches=2,sampling_steps=40*len(calls),
                prepared_sha256=pin["prepared_sha256"], model=pin["model"],
                next_stage="verified RGB and ReCam resize/crop",recam=False)
    immutable(work/"gate.json",gate,write)
    return dict(seconds=seconds,calls=len(calls),cold_matches=2,gate_sha256=sha(work/"gate.json"))


def infer(work, limit):
    report = {}
    remaining = limit
    for cam in CAMERAS:
        out = work/"formal"/cam
        done,n = sample(out,remaining,True)
        total = len(read(out/"manifest.json")["jobs"])
        report[cam] = dict(new_calls=n,completed=len(done),total=total,complete=len(done)==total)
        if remaining is not None:
            remaining -= n
            if not remaining:
                break
    return report


def paired_rows(sequence, outputs):
    require(set(outputs)==set(CAMERAS) and sequence["paired_frames"]==199
            and [p["raw"] for p in sequence["pairs"]]==list(range(199)) and all(
            [r["raw"] for r in outputs[cam]["rows"]]==list(range(199)) for cam in CAMERAS),
            "Require two ordered 199-frame series")
    pairs = []
    for pair in sequence["pairs"]:
        i = pair["raw"]
        require(pair["a3_active"] is False and not pair["front_left"]["changed"],"World state drift")
        record = dict(raw=i,timestamp_us=pair["timestamp_us"],a3_active=False)
        for cam in CAMERAS:
            r = outputs[cam]["rows"][i]
            active = pair[cam]["before"]>0 or (edge.edge_support(cam,i) and pair[cam]["changed"]>0)
            require(r["timestamp_us"]==record["timestamp_us"] and pair[cam]["after"]==0
                    and ((r["route"]=="static_c_visible_road") if active else
                         (r["route"]=="native_no_dominant_a3" and r["rgb_sha256"]==r["native_rgb"])),
                    "Mismatched paired repair")
            record[cam] = dict(sha256=r["sha256"],route=r["route"],offset_ms=pair[cam]["offset_ms"])
        pairs.append(record)
    return pairs


def compose(work, sequence, table, audit, gate, write=False):
    target = work.parent/"outputs"/CASE/"qwen"
    outputs = {}
    for cam in CAMERAS:
        out = work/"formal"/cam
        done,_ = sample(out)
        jobs = {j["raw"]:j for j in read(out/"manifest.json")["jobs"]}
        rows = []
        for row, pair in zip(table[cam],sequence["pairs"]):
            raw = row["raw"]
            name = c.key(raw)
            image, metrics = render_one(work,cam,row,out,jobs.get(raw),audit)
            path = target/cam/(name+".png")
            if metrics["route"]=="native_no_dominant_a3":
                copy_once(work.parent/"native"/CASE/cam/name/"native.png",path,write)
            digest = write_png(path,image,write)
            rows.append(dict(raw=raw,path=str(path),sha256=digest,rgb_sha256=q.pixel_sha(image),
                             native_rgb=row["rgb"],timestamp_us=pair["timestamp_us"],
                             exposure=row["exposure"],**metrics))
        outputs[cam] = dict(case=CASE,checkpoint=s.MODEL,camera=cam,method="qwen",verified=True,
            rows=rows,native_sha256=sha(work.parent/"native"/CASE/cam/"complete.json"),
            source_sha256=sha(work/"prepared.json"),predictions_sha256=sha(out/"predictions.json"),
            calls=len(done),native_only=len(rows)-len(done),seconds=sum(v["seconds"] for v in done.values()),
            fixed_reference=q.FIXED,seed=42,num_inference_steps=40,sampling_history=False,
            gate_sha256=gate["gate_sha256"],training_updates=0,human_verdict=None,recam=False)
    pairs = paired_rows(sequence,outputs)
    paired = dict(verified=True,case=CASE,checkpoint=s.MODEL,pairs=pairs,
                  native_sha256=sequence["native_sha256"],paired_frames=len(pairs),recam=False)
    immutable(work/"paired.json",paired,write)
    summary = dict(case=CASE,checkpoint=s.MODEL,verified=True,paired_frames=len(pairs),
                   paired_sha256=sha(work/"paired.json"),smoke=gate,streams={},recam=False,
                   left_route="front_left / native",human_verdict=None,training_updates=0)
    # Publish only after both views, including their physical pairing, passed.
    for cam,doc in outputs.items():
        path = target/cam/"complete.json"
        immutable(path,dict(doc,paired_sha256=summary["paired_sha256"]),write)
        rows = [r for r in doc["rows"] if r["route"]=="static_c_visible_road"]
        totals = {k:sum(r[k] for r in rows) for k in ("dark_native","dark_full","dark_refined",
                  "protected_changed","beyond_envelope","peer_changed","dynamic_changed","added_bright_pixels")}
        summary["streams"][cam] = dict(complete_sha256=sha(path),seconds=doc["seconds"],
            predictions=doc["calls"],native_only=doc["native_only"],totals=totals,
            remaining_dark_top_raws=[r["raw"] for r in sorted(rows,key=lambda r:-r["dark_refined"])[:8]])
    steps = handoff.run(work.parent,sequence,True)
    immutable(work/"handoff.json",steps,write)
    summary.update(handoff_sha256=sha(work/"handoff.json"),temporal=steps["summary"])
    immutable(work/"summary.json",summary,write)
    return summary


def execute(stage, root, work, limit):
    sequence,table,counts = check.inputs(root)
    audit = check.audit(root,sequence,table,counts)
    if stage=="audit":
        return audit
    prepared = prepare(work,table,audit,stage=="prepare")
    if stage=="prepare":
        return dict(counts=edge.counts(table),prepared=prepared)
    gate = smoke(work,table,audit,stage=="smoke",stage=="infer")
    if stage in ("smoke","verify-smoke"):
        return gate
    if stage=="infer":
        return infer(work,limit)
    return compose(work,sequence,table,audit,gate,stage=="compose")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["audit","prepare","smoke","verify-smoke","infer","compose","verify"])
    parser.add_argument("root",type=Path)
    parser.add_argument("--work",default="tri_a3_01")
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    work = root/args.work
    require(__debug__ and re.fullmatch(r"tri_a3_[A-Za-z0-9_]+",args.work) and not work.is_symlink()
            and (args.limit is None or (args.stage=="infer" and args.limit>0)), "Invalid invocation")
    if args.stage in ("audit","verify","verify-smoke"):
        doc = execute(args.stage,root,work,args.limit)
    else:
        work.mkdir(exist_ok=True)
        with (work/"batch.lock").open("a") as file:
            gpu_queue.lock(file)
            if args.stage=="prepare":
                speed.preflight(work)
            doc = execute(args.stage,root,work,args.limit)
    print(json.dumps(doc,allow_nan=False),flush=True)
    require(doc.get("verified",True),"Diagnostic check failed")


if __name__=="__main__":
    main()

