"""Real original-camera source, edited S1 35K condition. Controlled zero auxiliary offset.
Derived from single/window.py. The original immutable pair and formal driver are never edited.
"""
import json, os, sys, time
from pathlib import Path
from contextlib import nullcontext
import numpy as np
from PIL import Image
import tri_run as tr
import tri_cache_probe as probe
import tri_gpu_cache as memory
from tri_run import require, HERE, MODEL, CAM, sha, read, save, LEASE, immutable
c,window,prep=tr.sampler.c,tr.sampler.window,tr.sampler.prep
vendor_check,decode,destination=tr.sampler.vendor_check,tr.sampler.decode,tr.sampler.destination
VENDOR_SHA,VAE_SHA=tr.sampler.VENDOR_SHA,tr.sampler.VAE_SHA
KEEP=tr.sampler.OLD
ROUTE="scene065_lateral_actual_source_v1"
CASES=("right025","right05","left05")


def code():
    return dict(parent=tr.code(),version=sha(__file__),engine=probe.engine())


def key_folder(case,cam,start):
    require(case in CASES and cam in CAM and start in (0,78),"Unknown lateral experiment")
    return HERE/"gpu_runs"/(case+"_full01")/"tri"/cam/("boot_"+Path("/proc/1/stat").read_text().split()[21])/str(start)


def material(case,cam,start,files=False):
    from tri_observation import Scene
    scene=Scene(case)
    folder=key_folder(case,cam,start)
    root=folder.parents[3]
    path=folder/"inputs/pair.json"
    edits=read(path)
    native_path=root/"native"/case/cam/"complete.json"
    native=read(native_path)
    contract=read(KEEP/"keep_contract.json")
    camera="CAM_"+cam.upper()
    meta,=[r for r in contract["pairs"] if r["camera"]==camera and r["start"]==start]
    old=read(meta["path"])
    result=KEEP/"runs/keep"/camera/(f"w{start:03d}_{start+120:03d}_steps50")/"complete.json"
    orig=read(result)
    require(old["checkpoint_sha256"]==contract["checkpoint_sha256"]==edits["checkpoint_sha256"]==MODEL
        and meta["sha256"]==sha(meta["path"])==orig["identity"]["pair_sha256"] and orig["identity"]["seed"]==0
        and orig["finite_model_outputs"]==50 and old["lateral_offset_m"]==edits["lateral_offset_m"]==0
        and old["raw_start"]==edits["raw_start"]==start and old["camera"]==camera and old["source_condition_pose_equal"]
        and edits["case"]==native["case"]==case and edits["camera"]==native["camera"]==cam
        and edits["method"]=="native" and edits["root"]==str(root) and native["checkpoint"]==MODEL
        and read(root/"complete.json")["receipts"][cam]==sha(native_path)==edits["raw_capture_sha"]==edits["input_sha"]
        and len(native["rows"])==199 and len(old["rows"])==len(edits["rows"])==121,
        "Incompatible baseline and lateral capture")
    rows=[]
    for j,(original,current) in enumerate(zip(old["rows"],edits["rows"])):
        i=j+start
        row=native["rows"][i]
        source=original["source"]
        target=current["condition"]
        shift=np.array(row["edit"]["ego_delta"])
        delta=np.linalg.norm(shift)
        Ts=np.array(original["T_source_world_from_camera"])
        Ts[:3,3]+=scene.origins[i]
        calib=scene.calibration(i,cam,row)
        Tt=np.array(row["camera"])
        require(original["camera"]==camera and current["camera"]==cam and row["gold_error"]==0 and
            row["raw"]==original["raw"]==current["raw"]==i and current["step"]==j and
            abs(calib["exposure_timestamp_s"]-original["source_timestamp_s"])<1.e-6 and
            current["timestamp_s"]==i/10 and current["key"]==f"raw{i:03d}" and
            current["input_sha256"]==row["files"]["native.png"] and current["source"]==target and
            source["rgb_sha256"]!=target["rgb_sha256"] and np.max(abs(Ts[:3,:3]-Tt[:3,:3]))<1e-8 and
            np.max(abs(Tt[:3,3]-Ts[:3,3]-shift))<1.e-7 and row["edit"]["delete"] is None and
            np.max(np.abs(row["edit"]["a9_delta"]))==0 and delta<=.500001,
            "Camera or state changed at "+str(i))
        if delta<1.e-8:
            require(target["rgb_sha256"]==original["condition"]["rgb_sha256"],"Zero offset changed")
        if files:
            image=native_path.parent/f"raw{i:03d}"/"native.png"
            require(sha(image)==current["input_sha256"] and
                    all(sha(r["path"])==r["sha256"] for r in [source,target]),"Input digest")
            for entry in (source,target):
                with Image.open(entry["path"]) as x:
                    require(x.mode=="RGB" and x.size==(832,480) and
                            window.rgb_sha(x)==entry["rgb_sha256"],"Input pixel identity")
            with Image.open(image) as x:
                require(window.rgb_sha(prep.processed(x))==target["rgb_sha256"],"Condition changed")
        rows.append(dict(current,source=source,ego_delta_m=shift.tolist(),source_timestamp_s=original["source_timestamp_s"],
                    source_T=Ts.tolist(),target_T=Tt.tolist(),same_pose=bool(delta<1.e-8)))
    return dict(route=ROUTE,case=case,camera=cam,method="actual_to_lateral_35k",code=code(),root=str(root),
        checkpoint_sha256=MODEL,raw_start=start,fps=10,lateral_offset_m=0.,frame_count=121,
        keep_pair_sha256=meta["sha256"],keep_complete_sha256=sha(result),edited_pair_sha256=sha(path),
        native_capture_sha256=sha(native_path),source_is_condition=False,source_condition_pose_equal=False,rows=rows)


def validate_protocol(pair):
    require(pair==material(pair["case"],pair["camera"],pair["raw_start"]),"Pair no longer matches original inputs")


def validate_files(pair_path,pair):
    require(pair==material(pair["case"],pair["camera"],pair["raw_start"],True),"Revised files")


def prepare(case,cam,base,start):
    path=base/str(start)/"pair.json"
    immutable(path,material(case,cam,start,True))
    print("prepared",case,cam,start,sha(path),flush=True)
    return path


def verify(out):
    proof = c.read(out / "complete.json")
    ident = proof["identity"]
    require(proof["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE" and ident["route"] == ROUTE
            and ident["code"] == code() and ident["seed"] == 0 and ident["offset_m"] == 0.
            and ident["checkpoint_sha256"] == c.CHECKPOINT_SHA
            and len(proof["frames"]) == 121 and ident["steps"] == len(proof["calls"]),
            "Receipt mismatch")
    pair_path = Path(proof["pair_path"])
    require(c.sha(pair_path) == ident["pair_sha256"], "Pair changed")
    pair = c.read(pair_path)
    validate_protocol(pair)
    assert ident["offset_m"]==pair["lateral_offset_m"] and ident["raw_start"]==pair["raw_start"]
    require(ident["case"] == pair["case"] and ident["camera"] == pair["camera"], "Wrong camera or case")
    for name in ("video", "scores", "encoded_latents", "checkpoint"):
        require(c.sha(proof[name]["path"]) == proof[name]["sha256"], "Changed artifact " + name)
    for i, row in enumerate(proof["frames"]):
        require(row["step"] == row["index"] == i and row["key"] == pair["rows"][i]["key"]
                and c.sha(row["path"]) == row["sha256"], "Changed frame")
        with Image.open(row["path"]) as im:
            require(im.size == (832,480) and im.mode == "RGB" and window.rgb_sha(im) == row["rgb_sha256"],
                    "Output pixel mismatch")
    require(decode(proof["video"]["path"]) == proof["video"]["independent_ffmpeg_decoded_rgb_sha256"],
            "Video decode mismatch")
    require(proof["real_cuda_sampling_seconds"] == sum(r["cuda_seconds"] for r in proof["calls"]) > 0,
            "Invalid CUDA timing")
    if proof["phase"] == "restore":
        before = Path(proof["cold_restore_from"]) / "complete.json"
        require(c.sha(before) == proof["cold_restore_receipt_sha256"]
                and proof["cold_restore_all_frame_hashes_equal"] is True
                and [r["rgb_sha256"] for r in c.read(before)["frames"]] ==
                    [r["rgb_sha256"] for r in proof["frames"]], "Cold replay differs")
    if proof["phase"] == "formal":
        require(ident["steps"] == 50, "Formal step count changed")
    return proof


def artifact(path):
    return dict(path=str(path), sha256=c.sha(path))


def run(pair_path, out, phase, steps=None, restore=None):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    vendor_check()
    from recamdriving.pipeline import PipelineConfig, ReCamDrivingPipeline
    from recamdriving.camera import build_lateral_camera_condition
    from recamdriving.video import save_video, inspect_video
    require(torch.cuda.is_available(), "A visible GPU is required for sampling")
    torch.set_num_threads(4)
    pair_path, out = pair_path.resolve(strict=True), destination(out)
    require(out != pair_path.parent and out != restore, "Use a separate output directory")
    pair = c.read(pair_path)
    validate_files(pair_path, pair)
    prior = verify(restore) if restore else None
    if phase == "restore":
        require(prior and prior["phase"] in ("formal", "smoke"), "Expected a completed source run")
        steps = prior["identity"]["steps"]
    require(phase in ("smoke", "formal", "restore") and (phase == "restore") == bool(prior)
            and steps in (1,12,50) and (phase != "formal" or steps == 50), "Invalid sampling phase")
    deps = c.dependency_identity()
    require(deps["vendor_commit"] == VENDOR_SHA and deps["vae_sha256"] == VAE_SHA, "ReCam or VAE changed")
    ident = dict(route=ROUTE, pair_sha256=c.sha(pair_path), case=pair["case"], camera=pair["camera"],
                 checkpoint_sha256=c.CHECKPOINT_SHA, raw_start=pair["raw_start"], method=pair["method"],
                 steps=steps, seed=0, offset_m=pair["lateral_offset_m"], dependencies=deps, code=code())
    if prior:
        require(prior["identity"] == ident, "Input, sampler or dependency differs from original run")
    replay_path = str(restore) if restore else None
    if (out / "complete.json").exists():
        proof = verify(out)
        require(proof["identity"] == ident and proof["phase"] == phase
                and proof["cold_restore_from"] == replay_path, "Output directory already used")
        return proof
    attempt = out / "attempts" / f"{time.time_ns()}_{os.getpid()}"
    attempt.mkdir(parents=True)
    hardware = c.hardware()
    c.write(attempt / "identity.json", dict(identity=ident, phase=phase, hardware=hardware, created=c.now()))
    started = time.monotonic()
    calls = []

    def progress(status):
        c.write(out / "progress.json", dict(status=status, phase=phase, attempt=str(attempt),
                steps_done=len(calls), steps_total=steps, cuda_seconds=sum(r["cuda_seconds"] for r in calls),
                elapsed_seconds=time.monotonic()-started, time=c.now()))

    progress("LOADING_MODEL")
    pipeline = ReCamDrivingPipeline.from_pretrained(deps["model"], vae_path=deps["vae"], device="cuda")
    offset = ident["offset_m"]
    camera = build_lateral_camera_condition(offset, dtype=pipeline.dtype)
    expected = torch.eye(4, dtype=pipeline.dtype)[:3].reshape(1,12).repeat(62,1)
    expected[:31,3] = offset
    require(torch.equal(camera, expected), "Wrong lateral camera encoding")
    forward = pipeline.model.forward

    def observed(*args, **kwargs):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            value = forward(*args, **kwargs)
        require(torch.isfinite(value).all(), "Nonfinite DiT output")
        b.record()
        b.synchronize()
        calls.append(dict(step=len(calls)+1, cuda_seconds=a.elapsed_time(b)/1000,
                          peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        progress("DENOISING")
        return value

    pipeline.model.forward = observed
    with torch.inference_mode():
        if prior:
            progress("RESTORING_BOTH_INPUTS")
            saved = torch.load(prior["encoded_latents"]["path"], weights_only=True, map_location="cpu")
            require(saved["pair_sha256"] == ident["pair_sha256"], "Latent input binding mismatch")
            source = saved["source"].to("cuda", dtype=pipeline.dtype)
            condition = saved["condition"].to("cuda", dtype=pipeline.dtype)
            del saved
        else:
            progress("ENCODING_SOURCE")
            source = pipeline.encode_video(window.load_tensor(pair, "source"))
            progress("ENCODING_CONDITION")
            condition = pipeline.encode_video(window.load_tensor(pair, "condition"))
        for value in (source, condition):
            require(tuple(value.shape) == (1,16,31,60,104) and torch.isfinite(value).all(), "Bad VAE output")
        encoded = attempt / "encoded_latents.pt"
        torch.save(dict(source=source.cpu(), condition=condition.cpu(), pair_sha256=ident["pair_sha256"]), encoded)
        checkpoint = attempt / "checkpoint.json"
        c.write(checkpoint, dict(identity=ident, encoded_latents_sha256=c.sha(encoded),
                recovery="Reload released model and both VAE inputs, replay from fixed seed", sampler_midstep_resume=False))
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        cached=not (phase=="smoke" and steps==12)
        require(not memory.identical(torch,source,condition),"Collapsed source and condition")
        stats=dict(hits=0,misses=0,cache_bytes=0,enabled=cached,vae_hits=0,vae_calls=0 if prior else 2)
        begin.record()
        with memory.cached_attention(pipeline.model,torch,stats,steps) if cached else nullcontext():
            images = pipeline.generate_from_latents(source, condition, offset,
                      config=PipelineConfig(num_inference_steps=steps, seed=0))
        end.record()
        end.synchronize()
        event_seconds = begin.elapsed_time(end)/1000
    require(len(calls) == steps and len(images) == 121, "Sampler output incomplete")
    progress("VALIDATING")
    frames, scores = [], []
    (attempt / "frames").mkdir()
    previous = None
    for i, image in enumerate(images):
        row = pair["rows"][i]
        require(image.size == (832,480) and image.mode == "RGB", "Bad ReCam RGB frame")
        rgb = np.asarray(image)
        digest = window.rgb_sha(rgb)
        require(digest not in (row["source"]["rgb_sha256"], row["condition"]["rgb_sha256"]), "Output copied source")
        if prior:
            require(digest == prior["frames"][i]["rgb_sha256"], "Cold replay differs at " + row["key"])
        target = attempt / "frames" / (row["key"] + ".png")
        image.save(target, compress_level=3)
        frames.append(dict(index=i, step=i, key=row["key"], timestamp_s=row["timestamp_s"],
                           rgb_sha256=digest, **artifact(target)))
        with Image.open(row["condition"]["path"]) as src:
            score = window.score_rgb(rgb, np.asarray(src))
        mae = None if previous is None else float(np.abs(rgb.astype("f") - previous).mean())
        scores.append(dict(step=i, vs_edited_input=score, temporal_rgb_mae=mae))
        previous = rgb.astype("f")
    score_path = attempt / "scores.json"
    c.write(score_path, dict(rows=scores, independent_test_set=False, source_is_condition=False))
    video = attempt / "result_10hz.mp4"
    save_video(images, video, fps=10)
    info = inspect_video(video)
    require((info.frame_count, info.width, info.height, info.fps) == (121,832,480,10), "Bad video metadata")
    decoded = decode(video)
    proof = dict(status="DYNAMIC_RECAM_WINDOW_COMPLETE", phase=phase, identity=ident, hardware=hardware,
                 pair_path=str(pair_path), attempt=str(attempt), frames=frames, finite_model_outputs=len(calls),
                 calls=calls, performance=stats, real_cuda_sampling_seconds=sum(r["cuda_seconds"] for r in calls),
                 native_pipeline_gpu_event_seconds=event_seconds, wall_seconds=time.monotonic()-started,
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(), encoded_latents=artifact(encoded),
                 checkpoint=artifact(checkpoint), scores=artifact(score_path),
                 video=dict(frames=121, fps=10, independent_ffmpeg_decoded_rgb_sha256=decoded, **artifact(video)),
                 cold_restore_from=replay_path, cold_restore_all_frame_hashes_equal=True if prior else None,
                 cold_restore_receipt_sha256=c.sha(restore / "complete.json") if restore else None,
                 optimizer_updates=0, changed_neural_layers=False, created=c.now())
    c.write(attempt / "complete.json", proof)
    verify(attempt)
    c.write(out / "complete.json", proof)
    progress("COMPLETE")
    return proof




if __name__=="__main__":
    job,folder,case,cam,start=sys.argv[1:6]
    start=int(start)
    base=Path(folder).resolve()
    if job=="prepare":
        prepare(case,cam,base,start)
    else:
        fd=int(sys.argv[6])
        require(os.path.samestat(os.fstat(fd),LEASE.stat()),"Lease lost")
        tr.q.device(idle=True)
        phase,steps=tr.old.policy(job)
        root=base/str(start)
        pair=root/"pair.json"
        require(read(pair)["case"]==case and read(pair)["camera"]==cam and read(pair)["raw_start"]==start,"Wrong job")
        if job=="formal":
            gate=read(base.parents[1]/"gate.json")
            require(gate["verified"] and gate["code"]==code() and gate["real_cuda_s"]>=600
                    and gate["device"]==tr.runtime(),"Missing gate")
        result=run(pair,root/job,phase,steps,root/"smoke" if job=="restore" else None)
        print(case,cam,job,start,result["real_cuda_sampling_seconds"],result["performance"],flush=True)
