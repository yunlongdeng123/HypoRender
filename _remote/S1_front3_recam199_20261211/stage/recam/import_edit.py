"""Bind the final 199 Qwen layer composites as *both* ReCam inputs. CPU only."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image

from common import (CHECKPOINT_SHA,ROOT,VENDOR,WINDOWS,dependency_identity,now,
                    object_sha,read,sha,write)
from prepare_inputs import processed,rgb_sha,save_checked,verify_native

EXPERIMENT=ROOT.parent
QWEN=EXPERIMENT/'qwen'
SOURCE_MANIFEST=QWEN/'delivery_manifest.json'
ROLE='final Qwen per-frame static repair, composited with protected surviving actors'


def selected_rows():
    manifest=read(SOURCE_MANIFEST)
    assert manifest['checkpoint_sha256']==CHECKPOINT_SHA
    rows=[r for r in manifest['rows'] if r['stage']=='delete_qwen']
    assert len(rows)==199
    assert {r['raw'] for r in rows}==set(range(199))
    return sorted(rows,key=lambda r:r['raw'])


def import_edit():
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0,str(VENDOR/'src'))
    sources=selected_rows()
    source_content_sha=object_sha(sources)
    contract_path=ROOT/'delete_a9_qwen_contract.json'
    if contract_path.exists():
        previous=read(contract_path)
        assert previous['qwen_delete_rows_sha256']==source_content_sha
        for row in read(previous['prepared_manifest'])['rows']:
            assert sha(row['qwen_composite_path'])==row['qwen_composite_sha256']
            assert sha(row['source']['path'])==row['source']['sha256']
            assert row['source']==row['condition']
            assert sha(row['qwen_provenance_path'])==row['qwen_provenance_sha256']
        assert sha(previous['prepared_manifest'])==previous['prepared_manifest_sha256']
        for p in previous['pairs']:assert sha(p['path'])==p['sha256']
        print('EDIT_INPUTS_ALREADY_VERIFIED',flush=True)
        return
    keep=read(ROOT/'prepared/keep/manifest.json')
    front={r['raw']:r for r in keep['rows'] if r['camera']=='CAM_FRONT'}
    assert len(front)==199
    rows=[]
    for source in sources:
        raw=source['raw']
        expected=(QWEN/'run/exports/C'/f'{raw:03}'/'delete_a9.png').resolve()
        path=(EXPERIMENT/source['remote_file']).resolve()
        assert path==expected, (path,expected)
        assert source['width']==480 and source['height']==320
        assert sha(path)==source['sha256']
        prov=path.with_name('provenance.json')
        assert prov.is_file()
        provenance=read(prov)
        with Image.open(path) as image:
            image=image.convert('RGB')
            assert image.size==(480,320)
            transformed=processed(image)
            verify_native(image,transformed)
        data=save_checked(transformed,ROOT/'prepared/delete_a9_qwen/CAM_FRONT/final_composite'/f'raw{raw:03}.png')
        v=front[raw]
        row={key:v[key] for key in ('raw','camera','timestamp_s','model_timestamp','source_timestamp_s',
             'condition_timestamp_s','K_native','K_processed_pixel_center','K_processed_conventional',
             'pixel_resampling_affine','T_source_world_from_camera','T_target_world_from_camera',
             'source_target_pose_max_error','lateral_offset_m')}
        row.update(source=data,condition=data,qwen_composite_path=str(path),qwen_composite_sha256=source['sha256'],
                   qwen_provenance_path=str(prov),qwen_provenance_sha256=sha(prov),
                   qwen_delivery_row=source,native_preprocess_max_tensor_error=0.0,
                   edited_source_is_actual_ground_truth=False,includes_unedited_actual_reference=False,
                   source_processing=ROLE,condition_processing=ROLE)
        rows.append(row)
    identity=dict(checkpoint_sha256=CHECKPOINT_SHA,qwen_delete_rows_sha256=source_content_sha,
        qwen_composite_and_provenance_sha256=[dict(raw=r['raw'],composite=r['qwen_composite_sha256'],
             provenance=r['qwen_provenance_sha256']) for r in rows],
        import_runner_sha256=sha(Path(__file__)),keep_geometry_manifest_sha256=sha(ROOT/'prepared/keep/manifest.json'),
        preprocessing='identical released resize480x320->832x555 and y38 center crop; same edited image in both channels')
    prepared_id=object_sha(identity)
    frozen=ROOT/'prepared/delete_a9_qwen/qwen_delivery_snapshot.json'
    write(frozen,read(SOURCE_MANIFEST))
    manifest=ROOT/'prepared/delete_a9_qwen/manifest.json'
    write(manifest,dict(identity=identity,prepared_identity=prepared_id,rows=rows,
        source_is_actual_reference=False,source_includes_A9=False,both_channels_are_same_final_composite=True,
        frame_count=199,camera='CAM_FRONT',physical_offset_m=0.0,
        frozen_qwen_delivery_manifest_sha256=sha(frozen),created=now()))
    pairs=[]
    for start,end in WINDOWS:
        pair=ROOT/'pairs/delete_a9_qwen/CAM_FRONT'/f'w{start:03}_{end:03}.json'
        write(pair,dict(version=1,route='delete_a9_qwen',camera='CAM_FRONT',
            raw_start=start,raw_end=end,fps=10,frame_count=121,canvas_wh=[832,480],lateral_offset_m=0.,
            checkpoint_sha256=CHECKPOINT_SHA,prepared_identity=prepared_id,
            source_processing=ROLE,condition_processing=ROLE,source_includes_A9=False,
            source_condition_pose_equal=True,rows=[r for r in rows if start<=r['raw']<=end]))
        pairs.append(dict(camera='CAM_FRONT',start=start,end=end,path=str(pair),sha256=sha(pair)))
    keep_contract=read(ROOT/'keep_contract.json')
    write(contract_path,dict(version=1,route='delete_a9_qwen',status='CPU_INPUTS_VERIFIED',
        prepared_manifest=str(manifest),prepared_manifest_sha256=sha(manifest),prepared_identity=prepared_id,
        checkpoint_sha256=CHECKPOINT_SHA,qwen_delete_rows_sha256=source_content_sha,
        frozen_qwen_delivery_manifest=str(frozen),frozen_qwen_delivery_manifest_sha256=sha(frozen),
        formal_steps=50,seed=0,offset_m=0.,fps=10,cameras=['CAM_FRONT'],raw_count_per_camera=199,
        total_merged_frames=199,windows=[list(w) for w in WINDOWS],native_inference_frames=242,
        overlap_raw=[78,120],overlap_frames=43,merge=keep_contract['merge'],
        pairs=pairs,dependencies=dependency_identity(),both_inputs='same final Qwen layer composite',
        ground_truth_injection=False,zero_offset_training_support=keep_contract['zero_offset_training_support'],created=now()))
    write(ROOT/'checks/edit_inputs_ready.json',dict(status='PASSED',frames=199,
         qwen_rows_sha256=source_content_sha,contract_sha256=sha(contract_path),
         import_runner_sha256=sha(Path(__file__)),all_native_preprocess_tensor_errors_zero=True,
         both_channels_same_final_composite=True,ground_truth_injection=False,physical_offset_m=0,created=now()))
    print('EDIT_INPUTS_READY',flush=True)


if __name__=='__main__':import_edit()
