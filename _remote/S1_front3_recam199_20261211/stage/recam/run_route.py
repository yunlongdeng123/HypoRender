"""Idempotent smoke / per-camera 199-frame orchestration. No power or Git actions."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from common import (CAMERAS, CHECKPOINT_SHA, ENV_PYTHON, ROOT, WINDOWS,
                    decode_rgb24_video, dependency_identity, ffmpeg_binary, hardware,
                    now, read, run_checked, sha, write)
from run_window import code_identity, rgb_sha, score_rgb, verify_result


def run_window(pair, out, steps, restore=None, phase='engineering'):
    args=[ENV_PYTHON,ROOT/'run_window.py',pair,out,'--steps',steps,'--phase',phase]
    if restore:
        args += ['--restore',restore]
    run_checked(args)
    return verify_result(out)


def pair_path(route,camera,start,end):
    return ROOT/'pairs'/route/camera/f'w{start:03}_{end:03}.json'


def smoke():
    path=ROOT/'checks/smoke_passed.json'
    first_pair=pair_path('keep','CAM_FRONT',0,120)
    pair=read(first_pair)
    hardware_now=hardware()
    gate_identity=dict(code=code_identity(),prepared_identity=pair['prepared_identity'],
                       dependencies=dependency_identity(),gpu=hardware_now['gpu'],
                       checkpoint_sha256=CHECKPOINT_SHA,physical_offset_m=0)
    if path.exists():
        prior=read(path)
        assert prior['identity']==gate_identity and prior['status']=='PASSED'
        assert prior['real_cuda_sampling_seconds']>=600
        for receipt in prior['window_receipts']:
            assert sha(receipt['path'])==receipt['sha256']
            verify_result(Path(receipt['path']).parent)
        print('SMOKE_ALREADY_VERIFIED',flush=True)
        return
    write(ROOT/'smoke_state.json',dict(status='FIRST_NATIVE_121',time=now()))
    first=ROOT/'engineering/front_w000_120_12'
    a=run_window(first_pair,first,12)
    write(ROOT/'smoke_state.json',dict(status='COLD_MODEL_RELOAD_AND_FIXED_SEED_REPLAY',time=now()))
    restored=ROOT/'engineering/front_w000_120_12_cold_restore'
    b=run_window(first_pair,restored,12,restore=first)
    assert b['cold_restore_all_frame_hashes_equal'] is True
    assert [r['rgb_sha256'] for r in a['frames']]==[r['rgb_sha256'] for r in b['frames']]
    receipts=[first/'complete.json',restored/'complete.json']
    seconds=a['real_cuda_sampling_seconds']+b['real_cuda_sampling_seconds']
    index=0
    while seconds<600:
        index+=1
        extra=ROOT/'engineering'/f'additional_12_{index}'
        result=run_window(first_pair,extra,12)
        seconds+=result['real_cuda_sampling_seconds']
        receipts.append(extra/'complete.json')
    # Exercise the next real window using its actual inputs, full VAE and sampler entry.
    write(ROOT/'smoke_state.json',dict(status='NEXT_WINDOW_ENTRY',time=now()))
    second_pair=pair_path('keep','CAM_FRONT',78,198)
    assert second_pair.exists(), 'CPU preparation has not finished the second 121-frame context'
    next_out=ROOT/'engineering/front_w078_198_next_entry_1'
    next_result=run_window(second_pair,next_out,1)
    seconds+=next_result['real_cuda_sampling_seconds']
    receipts.append(next_out/'complete.json')
    contract=read(ROOT/'keep_contract.json')
    assert contract['prepared_identity']==pair['prepared_identity']
    for spec in contract['pairs']:
        assert sha(spec['path'])==spec['sha256']
    write(path,dict(status='PASSED',identity=gate_identity,real_cuda_sampling_seconds=seconds,
        window_receipts=[dict(path=str(p),sha256=sha(p)) for p in receipts],
        cold_restore='cold reload of released model/VAE plus saved encoded inputs; fixed-seed full 12-step replay',
        sampler_midstep_resume=False,all_121_restored_rgb_hashes_equal=True,
        finite_loss='inference only: finite native model outputs and decoded RGB',
        saved_state=True,actual_scores_saved=True,independent_media_decode=True,
        next_window_entry_passed=True,formal_steps_unchanged=50,engineering_steps_separate=True,
        keep_contract_sha256=sha(ROOT/'keep_contract.json'),optimizer_updates=0,created=now()))
    write(ROOT/'smoke_state.json',dict(status='PASSED',time=now(),real_cuda_sampling_seconds=seconds))
    print('SMOKE_PASSED',seconds,flush=True)


def array(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def decode_video(path,expected_count):
    hashes=decode_rgb24_video(path,expected_count)
    return dict(path=str(path),sha256=sha(path),frames=expected_count,fps=10,width=832,height=480,
                independent_ffmpeg_decoded_rgb_sha256=hashes)


def encode_video(directory,path):
    temp=path.with_name(path.stem+'.partial.mp4')
    run_checked([ffmpeg_binary(),'-y','-v','error','-framerate','10','-start_number','0','-i',directory/'raw%03d.png',
                 '-frames:v','199','-c:v','libx264','-crf','18','-preset','medium','-pix_fmt','yuv420p',temp])
    proof=decode_video(temp,199)
    temp.replace(path)
    proof['path']=str(path)
    return proof


def verify_merged(out):
    result=read(out/'complete.json')
    assert result['status']=='RECAM_199_COMPLETE' and len(result['rows'])==199
    assert [r['raw'] for r in result['rows']]==list(range(199))
    for row in result['rows']:
        assert sha(row['frame_path'])==row['frame_sha256']
        assert rgb_sha(array(row['frame_path']))==row['frame_rgb_sha256']
        assert sha(row['webp_path'])==row['webp_sha256']
    assert sha(result['video']['path'])==result['video']['sha256']
    assert sha(result['overlap_metrics']['path'])==result['overlap_metrics']['sha256']
    return result


def merge(route,camera,receipts,contract):
    out=ROOT/'merged'/route/camera
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        prior=verify_merged(out)
        assert prior['contract_sha256']==sha(ROOT/(route+'_contract.json'))
        assert prior['code']==code_identity()
        return
    windows=[verify_result(p.parent) for p in receipts]
    indexes=[{r['raw']:r for r in w['frames']} for w in windows]
    overlap=[]
    review=out/'overlap_review'
    review.mkdir(exist_ok=True)
    for raw in range(78,121):
        a,b=(array(index[raw]['path']) for index in indexes)
        overlap.append(dict(raw=raw,**score_rgb(a,b)))
        if raw in (78,89,98,99,109,120):
            diff=np.clip(np.abs(a.astype(float)-b)*4,0,255).astype(np.uint8)
            Image.fromarray(np.concatenate((a,b,diff),axis=1)).save(review/f'raw{raw:03}_w1_w2_absdiff4.jpg',quality=90)
    frames=out/'frames'
    frames.mkdir(exist_ok=True)
    media=ROOT/'release/media'/route/camera
    media.mkdir(parents=True,exist_ok=True)
    rows=[]
    for raw in range(199):
        donor=0 if raw<=98 else 1
        item=indexes[donor][raw]
        target=frames/f'raw{raw:03}.png'
        if target.exists():
            assert sha(target)==item['sha256']
        else:
            os.link(item['path'],target)
        webp=media/f'raw{raw:03}.webp'
        image=Image.open(target).convert('RGB')
        image.save(webp,format='WEBP',quality=90,method=4)
        with Image.open(webp) as check:
            assert check.size==(832,480)
            decoded_hash=rgb_sha(check.convert('RGB'))
        rows.append(dict(raw=raw,camera=camera,stage='recam' if route=='keep' else 'delete_recam',
            frame_path=str(target),frame_sha256=sha(target),frame_rgb_sha256=item['rgb_sha256'],
            webp_path=str(webp),webp_sha256=sha(webp),webp_decoded_rgb_sha256=decoded_hash,width=832,height=480,
            file=str(webp.relative_to(ROOT/'release')),donor_window=item['donor_window'],
            donor_raw=raw,donor_index=item['donor_index'],window_receipt=str(receipts[donor]),
            window_receipt_sha256=sha(receipts[donor]),steps=50,seed=0,offset_m=0,
            provenance='released ReCamDriving output from same-camera 0m window; fixed hard-cut at raw98/99'))
    # A direct discontinuity measurement is accompanied by each donor's own transition.
    seam=dict(cut_between_raw=[98,99],merged_rgb_mae=score_rgb(array(indexes[0][98]['path']),array(indexes[1][99]['path']))['mae_gray'],
        first_window_same_transition_mae=score_rgb(array(indexes[0][98]['path']),array(indexes[0][99]['path']))['mae_gray'],
        second_window_same_transition_mae=score_rgb(array(indexes[1][98]['path']),array(indexes[1][99]['path']))['mae_gray'])
    write(out/'overlap_metrics.json',dict(overlap_raw=[78,120],rows=overlap,seam=seam,
        mean_overlap_mae=float(np.mean([r['mae_gray'] for r in overlap])),
        mean_overlap_psnr_db=float(np.mean([r['psnr_db'] for r in overlap])),
        merge_policy=contract['merge'],scientific_quality_verdict='pending',human_verdict=None))
    video=encode_video(frames,media/'result_199_10hz.mp4')
    result=dict(status='RECAM_199_COMPLETE',route=route,camera=camera,code=code_identity(),
        checkpoint_sha256=CHECKPOINT_SHA,contract_sha256=sha(ROOT/(route+'_contract.json')),
        source_manifest_sha256=contract['prepared_manifest_sha256'],
        rows=rows,video=video,window_receipts=[dict(path=str(p),sha256=sha(p)) for p in receipts],
        native_window_frames=242,merged_frames=199,overlap_frames=43,merge_policy=contract['merge'],
        overlap_metrics=dict(path=str(out/'overlap_metrics.json'),sha256=sha(out/'overlap_metrics.json')),
        all_frames_true_native_model_output=True,physical_offset_m=0,no_training_updates=True,
        source_is_actual_reference=route=='keep',source_is_edited_qwen_composite=route!='keep',
        scientific_quality_verdict='pending',human_verdict=None,created=now())
    write(out/'complete.json',result)
    verify_merged(out)
    release_rows=[{**r,'sha256':r['webp_sha256']} for r in rows]
    write(ROOT/'release'/f'{route}_{camera}_manifest.json',dict(route=route,camera=camera,rows=release_rows,
        video=video,source_receipt=str(out/'complete.json'),source_receipt_sha256=sha(out/'complete.json'),
        overlap_summary=dict(seam=seam,mean_mae=float(np.mean([r['mae_gray'] for r in overlap]))),
        geometry='original physical camera, offset0; public resize/crop common to source and condition',
        quality_verdict='pending',human_verdict=None))


def formal(route,camera):
    gate=read(ROOT/'checks/smoke_passed.json')
    assert gate['status']=='PASSED' and gate['real_cuda_sampling_seconds']>=600
    assert gate['identity']['code']==code_identity()
    assert gate['identity']['dependencies']==dependency_identity()
    assert gate['identity']['gpu']==hardware()['gpu']
    contract=read(ROOT/(route+'_contract.json'))
    assert contract['formal_steps']==50 and contract['offset_m']==0 and contract['seed']==0
    if route=='keep':
        assert contract['prepared_identity']==gate['identity']['prepared_identity']
        assert gate['keep_contract_sha256']==sha(ROOT/'keep_contract.json')
    out=ROOT/'merged'/route/camera
    if (out/'complete.json').exists():
        result=verify_merged(out)
        assert result['contract_sha256']==sha(ROOT/(route+'_contract.json'))
        print('RECAM_199_ALREADY_VERIFIED',route,camera,flush=True)
        return
    receipts=[]
    for start,end in WINDOWS:
        pair=pair_path(route,camera,start,end)
        matched=[p for p in contract['pairs'] if p['path']==str(pair)]
        assert len(matched)==1 and sha(pair)==matched[0]['sha256']
        target=ROOT/'runs'/route/camera/f'w{start:03}_{end:03}_steps50'
        write(ROOT/f'{route}_{camera}_state.json',dict(status='NATIVE_WINDOW',window=[start,end],time=now()))
        run_window(pair,target,50,phase='formal')
        receipts.append(target/'complete.json')
    write(ROOT/f'{route}_{camera}_state.json',dict(status='MERGING_AND_OVERLAP_AUDIT',time=now()))
    merge(route,camera,receipts,contract)
    write(ROOT/f'{route}_{camera}_state.json',dict(status='COMPLETE',time=now(),receipt_sha256=sha(out/'complete.json')))
    print('RECAM_199_COMPLETE',route,camera,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('smoke','keep','delete_a9_qwen'))
    parser.add_argument('--camera',choices=CAMERAS,default='CAM_FRONT')
    args=parser.parse_args()
    if args.action=='smoke':smoke()
    else:formal(args.action,args.camera)
