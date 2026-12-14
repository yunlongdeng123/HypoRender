"""ReCam on original exposures. The external controller owns the single GPU lease."""
from pathlib import Path
import json,time,sys,os,argparse
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from recam_bridge import (CAMERAS, VENDOR_SHA, VAE_SHA, c, OLD, window, prep, code as parent_code,
                          destination, vendor_check, require, decode, artifact)
ROUTE='scene065_single_variable'
CASES=['a7_delete','a9_speed','ego_right_1']
def code():
    return dict(parent=parent_code(),single=c.sha(__file__))

def source(root,case,cam,method):
    assert case in CASES and cam in CAMERAS
    path=root/'native'/case/cam/'complete.json'
    ref=c.read(path)
    assert not ref['probe'] and ref['case']==case and ref['camera']==cam and ref['checkpoint']==c.CHECKPOINT_SHA
    assert [r['raw'] for r in ref['rows']]==list(range(199)) and all(r['gold_error']==0 for r in ref['rows'])
    if method=='native':
        series=[dict(raw=i,path=str(path.parent/f'raw{i:03d}/native.png'),sha256=r['files']['native.png'])
                for i,r in enumerate(ref['rows'])]
        proof=path
    else:
        assert method in ('qwen','candidate')
        proof=root/'outputs'/case/method/cam/'complete.json'
        d=c.read(proof)
        assert d['checkpoint']==c.CHECKPOINT_SHA and d['case']==case and d['camera']==cam and d['method']==method
        series=d['rows']
    assert [r['raw'] for r in series]==list(range(199))
    actual={}
    if case=='ego_right_1':
        assert cam=='front' and method=='native'
        p=OLD/'prepared/keep/manifest.json'
        assert c.sha(p)==c.read(OLD/'keep_contract.json')['prepared_manifest_sha256']
        actual={r['raw']:r['source'] for r in c.read(p)['rows'] if r['camera']=='CAM_FRONT'}
        assert len(actual)==199
        speed=c.read(HERE/'speed.json')
        assert all(r['edit']=={'shift':v['ego_right_map_m']} and abs(np.linalg.norm(v['ego_right_map_m'])-1)<1e-6
                   for r,v in zip(ref['rows'],speed['rows']))
    return series,actual,c.sha(proof),c.sha(path)

def validate_protocol(pair):
    start=pair['raw_start']
    assert pair['route']==ROUTE and pair['case'] in CASES and pair['camera'] in CAMERAS
    assert start in (0,78) and pair['fps']==10 and pair['checkpoint_sha256']==c.CHECKPOINT_SHA
    assert pair['lateral_offset_m']==(1. if pair['case']=='ego_right_1' else 0.) and pair['code']==code()
    assert len(pair['rows'])==121
    for i,row in enumerate(pair['rows']):
        assert (row['step'],row['raw'],row['key'],row['timestamp_s'])==(i,start+i,f'raw{start+i:03d}',(start+i)/10)
        assert (row['source']==row['condition'])==(pair['lateral_offset_m']==0)

def validate_files(pair_path,pair):
    validate_protocol(pair)
    series,actual,h,base=source(Path(pair['root']),pair['case'],pair['camera'],pair['method'])
    assert pair['input_sha']==h and pair['raw_capture_sha']==base
    for row in pair['rows']:
        i=row['raw']
        img=series[i]
        assert c.sha(img['path'])==img['sha256']==row['input_sha256']
        if actual:assert row['source']==actual[i]
        for item in (row['source'],row['condition']):
            assert c.sha(item['path'])==item['sha256']
        assert Path(row['condition']['path'])==pair_path.parent/'frames'/(row['key']+'.png')
        with Image.open(img['path']) as original,Image.open(row['condition']['path']) as target:
            assert original.size==(480,320) and original.mode=='RGB'
            assert target.size==(832,480) and target.mode=='RGB'
            assert row['condition']['rgb_sha256']==window.rgb_sha(target)==window.rgb_sha(prep.processed(original))

def prepare(root,case,cam,method,start,out):
    import torch
    torch.set_num_threads(2)
    vendor_check()
    root=root.resolve(strict=True)
    out=destination(out)
    meta=out/'pair.json'
    if meta.exists():
        pair=c.read(meta)
        assert [pair[k] for k in ('root','case','camera','method','raw_start')]==[str(root),case,cam,method,start]
        validate_files(meta,pair)
        return meta
    series,actual,h,base=source(root,case,cam,method)
    rows=[]
    for i in range(start,start+121):
        inp=series[i]
        assert c.sha(inp['path'])==inp['sha256']
        key=f'raw{i:03d}'
        with Image.open(inp['path']) as original:
            target=prep.processed(original)
            prep.verify_native(original,target)
            data=prep.save_checked(target,out/'frames'/(key+'.png'))
        src=actual[i] if actual else data
        rows.append(dict(key=key,raw=i,step=i-start,timestamp_s=i/10,camera=cam,input_sha256=inp['sha256'],
                         source=src,condition=data))
    pair=dict(route=ROUTE,root=str(root),case=case,camera=cam,method=method,code=code(),raw_start=start,fps=10,
              input_sha=h,raw_capture_sha=base,frame_count=121,checkpoint_sha256=c.CHECKPOINT_SHA,
              lateral_offset_m=1. if actual else 0.,rows=rows)
    validate_files(meta,pair)
    c.write(meta,pair)
    return meta

def verify(out):
    proof = c.read(out / "complete.json")
    ident = proof["identity"]
    require(proof["status"] == "DYNAMIC_RECAM_WINDOW_COMPLETE" and ident["route"] == ROUTE
            and ident["code"] == code() and ident["seed"] == 0 and ident["offset_m"] in (0.,1.)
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
        begin.record()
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
    c.write(score_path, dict(rows=scores, independent_test_set=False, source_is_condition=(offset==0)))
    video = attempt / "result_10hz.mp4"
    save_video(images, video, fps=10)
    info = inspect_video(video)
    require((info.frame_count, info.width, info.height, info.fps) == (121,832,480,10), "Bad video metadata")
    decoded = decode(video)
    proof = dict(status="DYNAMIC_RECAM_WINDOW_COMPLETE", phase=phase, identity=ident, hardware=hardware,
                 pair_path=str(pair_path), attempt=str(attempt), frames=frames, finite_model_outputs=len(calls),
                 calls=calls, real_cuda_sampling_seconds=sum(r["cuda_seconds"] for r in calls),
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



def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('prepare','smoke','restore','formal','verify'))
    p.add_argument('root',type=Path)
    p.add_argument('case',choices=CASES)
    p.add_argument('camera',choices=CAMERAS)
    p.add_argument('method',choices=('native','qwen','candidate'))
    p.add_argument('start',type=int,choices=(0,78))
    p.add_argument('--steps',type=int,choices=(1,12),default=12)
    args=p.parse_args()
    assert __debug__
    root=args.root.resolve()
    work=root/'recam'/args.case/args.camera/args.method/str(args.start)
    pair=prepare(root,args.case,args.camera,args.method,args.start,work/'inputs')
    if args.mode=='prepare':
        print('PREPARED',pair,c.sha(pair))
        return
    if args.mode=='verify':
        result=verify(work/'formal')
    else:
        prior=work/'smoke' if args.mode=='restore' else None
        out=work/('entry' if args.mode=='smoke' and args.steps==1 else args.mode)
        result=run(pair,out,args.mode,50 if args.mode=='formal' else args.steps,prior)
    print('VERIFIED',args.case,args.camera,args.start,result['phase'],result['real_cuda_sampling_seconds'])

if __name__=='__main__':main()
