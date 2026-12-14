"""Run the released ReCam model on one *true* 121-frame, zero-offset window."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from common import (BASE, CHECKPOINT_SHA, ROOT, VENDOR, decode_rgb24_video, dependency_identity,
                    hardware, now, read, sha, write)

sys.path.insert(0,str(VENDOR/'src'))


def code_identity():
    return {name:sha(ROOT/name) for name in ('common.py','run_window.py','run_route.py')}


def rgb_sha(array):
    return hashlib.sha256(np.asarray(array,dtype=np.uint8).tobytes()).hexdigest()


def verify_result(out):
    proof = read(out/'complete.json')
    assert proof['status'] == 'NATIVE_RECAM_WINDOW_COMPLETE' and len(proof['frames']) == 121
    for r in proof['frames']:
        path=Path(r['path'])
        assert sha(path) == r['sha256']
        with Image.open(path) as image:
            assert image.size == (832,480) and rgb_sha(image.convert('RGB')) == r['rgb_sha256']
    assert sha(Path(proof['video']['path'])) == proof['video']['sha256']
    assert sha(Path(proof['encoded_latents']['path'])) == proof['encoded_latents']['sha256']
    assert sha(Path(proof['scores']['path'])) == proof['scores']['sha256']
    return proof


def load_tensor(pair, role):
    import torch
    from recamdriving.video import preprocess_frame
    tensors=[]
    for row in pair['rows']:
        item=row[role]
        assert sha(item['path']) == item['sha256']
        with Image.open(item['path']) as image:
            image=image.convert('RGB')
            assert image.size == (832,480) and rgb_sha(image) == item['rgb_sha256']
            tensor=preprocess_frame(image)
        assert tuple(tensor.shape) == (3,480,832)
        tensors.append(tensor)
    value=torch.stack(tensors,dim=1).unsqueeze(0)
    assert tuple(value.shape) == (1,3,121,480,832) and torch.isfinite(value).all()
    return value


def score_rgb(a,b):
    d=a.astype(np.float64)-b.astype(np.float64)
    mse=float(np.square(d).mean())
    return dict(psnr_db=float(-10*np.log10(max(mse/(255**2),1e-12))),mae_gray=float(np.abs(d).mean()))


def run(pair_path,out,steps,restore=None,phase='engineering'):
    import torch
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from recamdriving.pipeline import PipelineConfig,ReCamDrivingPipeline
    from recamdriving.video import inspect_video,save_video
    from recamdriving.camera import build_lateral_camera_condition
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    pair=read(pair_path)
    assert pair['checkpoint_sha256'] == CHECKPOINT_SHA and pair['lateral_offset_m'] == 0
    assert pair['frame_count'] == len(pair['rows']) == 121 and pair['fps'] == 10
    assert [r['raw'] for r in pair['rows']] == list(range(pair['raw_start'],pair['raw_end']+1))
    assert all(r['camera'] == pair['camera'] for r in pair['rows'])
    assert pair['source_condition_pose_equal'] is True
    if pair['route'] == 'delete_a9_qwen':
        assert pair['source_includes_A9'] is False
        assert all(r['source']['sha256']==r['condition']['sha256'] for r in pair['rows'])
        assert pair['source_processing'] == 'final Qwen per-frame static repair, composited with protected surviving actors'
    else:
        assert pair['route']=='keep' and pair['source_includes_A9'] is True
    dependencies=dependency_identity()
    identity=dict(pair_sha256=sha(pair_path),prepared_identity=pair['prepared_identity'],
                  checkpoint_sha256=CHECKPOINT_SHA,camera=pair['camera'],route=pair['route'],
                  raw_start=pair['raw_start'],raw_end=pair['raw_end'],steps=steps,seed=0,
                  offset_m=0.0,dependencies=dependencies,code=code_identity())
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        proof=verify_result(out)
        assert proof['identity']==identity
        print('ALREADY_VERIFIED',str(out),flush=True)
        return
    attempt=out/'attempts'/f'{time.time_ns()}_{os.getpid()}'
    attempt.mkdir(parents=True)
    write(attempt/'identity.json',dict(identity=identity,phase=phase,hardware=hardware(),created=now()))
    write(out/'progress.json',dict(status='LOADING_MODEL',phase=phase,attempt=str(attempt),time=now()))
    started=time.monotonic()
    pipeline=ReCamDrivingPipeline.from_pretrained(dependencies['model'],vae_path=dependencies['vae'],device='cuda')
    # Both source and target camera conditions must be literal identity at 0m.
    camera=build_lateral_camera_condition(0,dtype=pipeline.dtype)
    eye=torch.eye(4,dtype=pipeline.dtype)[:3].reshape(1,12).expand(62,-1)
    assert camera.shape==(62,12) and torch.equal(camera,eye)
    calls=[]
    native_forward=pipeline.model.forward
    def observed(*args,**kwargs):
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            if not calls and phase=='engineering' and not restore:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as profiler:
                    result=native_forward(*args,**kwargs)
                operators=[x.key for x in profiler.key_averages() if any(w in x.key.lower() for w in ('attention','flash','efficient'))]
                write(attempt/'attention_backend.json',dict(operators=operators,input_shape=list(args[0].shape)))
            else:
                result=native_forward(*args,**kwargs)
        assert torch.isfinite(result).all(),'Nonfinite native DiT output'
        end.record();end.synchronize()
        calls.append(dict(step=len(calls)+1,cuda_seconds=begin.elapsed_time(end)/1000,
                          peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        write(out/'progress.json',dict(status='DENOISING',phase=phase,attempt=str(attempt),
            steps_done=len(calls),steps_total=steps,cuda_seconds=sum(c['cuda_seconds'] for c in calls),
            elapsed_seconds=time.monotonic()-started,time=now()))
        return result
    pipeline.model.forward=observed
    with torch.inference_mode():
        if restore:
            prior=verify_result(restore)
            assert prior['identity']==identity
            encoded=prior['encoded_latents']
            assert sha(encoded['path']) == encoded['sha256']
            saved=torch.load(encoded['path'],map_location='cpu',weights_only=True)
            assert saved['pair_sha256']==identity['pair_sha256']
            source=saved['source'].to('cuda',dtype=pipeline.dtype)
            condition=saved['condition'].to('cuda',dtype=pipeline.dtype)
            del saved
        else:
            write(out/'progress.json',dict(status='ENCODING_SOURCE',phase=phase,attempt=str(attempt),time=now()))
            value=load_tensor(pair,'source')
            source=pipeline.encode_video(value)
            del value
            write(out/'progress.json',dict(status='ENCODING_CONDITION',phase=phase,attempt=str(attempt),time=now()))
            value=load_tensor(pair,'condition')
            condition=pipeline.encode_video(value)
            del value
        for value in (source,condition):
            assert tuple(value.shape)==(1,16,31,60,104) and torch.isfinite(value).all()
        encoded_path=attempt/'encoded_latents.pt'
        torch.save(dict(source=source.cpu(),condition=condition.cpu(),pair_sha256=identity['pair_sha256']),encoded_path)
        write(attempt/'checkpoint.json',dict(identity=identity,encoded_latents_sha256=sha(encoded_path),
              recovery='reload released model and VAE; restore both encoded inputs; fixed-seed full sampler replay',
              sampler_midstep_resume=False))
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        frames=pipeline.generate_from_latents(source,condition,0.0,
                  config=PipelineConfig(num_inference_steps=steps,seed=0))
        end.record();end.synchronize()
        pipeline_seconds=begin.elapsed_time(end)/1000
    assert len(calls)==steps and len(frames)==121 and all(f.size==(832,480) for f in frames)
    frame_rows,scores=[],[]
    (attempt/'frames').mkdir()
    previous=None
    for index,(image,row) in enumerate(zip(frames,pair['rows'])):
        image=image.convert('RGB')
        array=np.asarray(image)
        digest=rgb_sha(array)
        assert digest not in (row['source']['rgb_sha256'],row['condition']['rgb_sha256']), 'Output copied an input'
        target=attempt/'frames'/f"raw{row['raw']:03}.png"
        image.save(target,compress_level=3)
        with Image.open(target) as check:
            assert np.array_equal(np.asarray(check),array)
        frame_rows.append(dict(raw=row['raw'],index=index,path=str(target),sha256=sha(target),rgb_sha256=digest,
            width=832,height=480,donor_window=[pair['raw_start'],pair['raw_end']],donor_index=index,
            provenance='actual released ReCamDriving generate_from_latents output; offset0; seed0',
            copied_source=False,copied_condition=False))
        with Image.open(row['source']['path']) as ref:
            actual=np.asarray(ref.convert('RGB'))
        with Image.open(row['condition']['path']) as ref:
            native=np.asarray(ref.convert('RGB'))
        scores.append(dict(raw=row['raw'],output_vs_source=score_rgb(array,actual),
                           output_vs_condition=score_rgb(array,native),
                           condition_vs_source=score_rgb(native,actual),
                           temporal_rgb_mae=None if previous is None else float(np.abs(array.astype(float)-previous).mean())))
        previous=array.astype(float)
    assert len({r['rgb_sha256'] for r in frame_rows})==121
    if restore:
        assert [r['rgb_sha256'] for r in frame_rows]==[r['rgb_sha256'] for r in prior['frames']], 'Cold replay differs'
    write(attempt/'scores.json',dict(rows=scores,source_is_conditioning_reference=True,
        independent_test_set=False,interpretation='same-camera reconstruction/reference comparisons; no unseen-view claim'))
    video_path=attempt/'result_10hz.mp4'
    save_video(frames,video_path,fps=10)
    info=inspect_video(video_path)
    assert (info.frame_count,info.width,info.height,info.fps)==(121,832,480,10)
    # Independent FFmpeg rawvideo decoding records actual encoded media hashes.
    decoded_sha=decode_rgb24_video(video_path,121)
    result=dict(status='NATIVE_RECAM_WINDOW_COMPLETE',identity=identity,phase=phase,hardware=hardware(),
        attempt=str(attempt),frames=frame_rows,finite_model_outputs=len(calls),calls=calls,
        real_cuda_sampling_seconds=sum(c['cuda_seconds'] for c in calls),
        native_pipeline_gpu_event_seconds=pipeline_seconds,wall_seconds=time.monotonic()-started,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        encoded_latents=dict(path=str(encoded_path),sha256=sha(encoded_path)),
        scores=dict(path=str(attempt/'scores.json'),sha256=sha(attempt/'scores.json')),
        video=dict(path=str(video_path),sha256=sha(video_path),frames=121,fps=10,
                   independent_ffmpeg_decoded_rgb_sha256=decoded_sha),
        cold_restore_from=str(restore) if restore else None,
        cold_restore_all_frame_hashes_equal=True if restore else None,
        changed_neural_layers=False,optimizer_updates=0,created=now())
    write(out/'complete.json',result)
    verify_result(out)
    write(out/'progress.json',dict(status='COMPLETE',time=now(),receipt_sha256=sha(out/'complete.json')))
    print('NATIVE_RECAM_WINDOW_COMPLETE',str(out),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,choices=(1,12,50),required=True)
    parser.add_argument('--restore',type=Path)
    parser.add_argument('--phase',choices=('engineering','formal'),default='engineering')
    a=parser.parse_args()
    run(a.pair,a.output,a.steps,a.restore,a.phase)
