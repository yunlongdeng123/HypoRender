"""Prepare all 597 same-camera pairs, preserving the real public preprocessing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from common import (BASE, CAMERAS, CHECKPOINT_SHA, ROOT, UPSTREAM, VENDOR, WINDOWS,
                    ENV_PYTHON, dependency_identity, hardware, now, object_sha,
                    read, register_spec, sha, write)


def rgb_sha(array):
    return hashlib.sha256(np.asarray(array, dtype=np.uint8).tobytes()).hexdigest()


def processed(image):
    """PIL branch of torchvision's released bilinear resize and center crop."""
    image = image.convert('RGB')
    width, height = image.size
    scale = max(832 / width, 480 / height)
    resized = (round(width * scale), round(height * scale))
    left, top = round((resized[0] - 832) / 2), round((resized[1] - 480) / 2)
    return image.resize(resized, Image.Resampling.BILINEAR).crop((left, top, left + 832, top + 480))


def save_checked(image, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with Image.open(dest) as prior:
            assert np.array_equal(np.asarray(prior.convert('RGB')), np.asarray(image)), dest
    else:
        temp = dest.with_suffix('.partial.png')
        image.save(temp, compress_level=3)
        temp.replace(dest)
    return dict(path=str(dest), sha256=sha(dest), rgb_sha256=rgb_sha(image), width=832, height=480)


def verify_native(image, expected):
    import torch
    from recamdriving.video import preprocess_frame
    native = preprocess_frame(image)
    assert tuple(native.shape) == (3, 480, 832) and torch.isfinite(native).all()
    manual = torch.from_numpy(np.array(expected)).permute(2, 0, 1).float().div_(255).mul_(2).sub_(1)
    assert torch.equal(native, manual), float((native-manual).abs().max())
    return 0.0


def make_pair(camera, start, end, rows, prepared_identity, output):
    subset = [r for r in rows if r['camera'] == camera and start <= r['raw'] <= end]
    assert [r['raw'] for r in subset] == list(range(start, end+1)) and len(subset) == 121
    payload = dict(version=1, route='keep', camera=camera, raw_start=start, raw_end=end,
                   fps=10, frame_count=121, canvas_wh=[832,480], lateral_offset_m=0.0,
                   checkpoint_sha256=CHECKPOINT_SHA, prepared_identity=prepared_identity,
                   source_processing='same-camera same-time actual rectified RGB',
                   condition_processing='selected S1 35K original physical-camera RGB',
                   source_includes_A9=True, source_condition_pose_equal=True,
                   rows=subset)
    write(output, payload)
    return dict(camera=camera, start=start, end=end, path=str(output), sha256=sha(output))


def prepare():
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(VENDOR / 'src'))
    ROOT.mkdir(parents=True, exist_ok=True)
    write(ROOT/'cpu_state.json', dict(status='PREPARING_KEEP', time=now(), pid=__import__('os').getpid()))
    config = read(UPSTREAM/'config_C.json')
    view_path = Path(config['front3_views'])
    assert sha(view_path) == config['front3_views_sha256']
    views = read(view_path)
    by_key = {(r['raw'],r['camera']): r for r in views}
    assert len(by_key) == len(views) == 597
    assert set(by_key) == {(r,c) for r in range(199) for c in CAMERAS}
    selected = read(UPSTREAM/'extension40/selected.json')
    assert selected['step'] == 35000 and selected['sha256'] == CHECKPOINT_SHA
    assert sha(Path(selected['checkpoint'])) == CHECKPOINT_SHA
    strips = UPSTREAM/'extension40/media/step_035000'
    strip_manifest = read(strips/'manifest.json')
    assert strip_manifest['sha256'] == CHECKPOINT_SHA and strip_manifest['engineering'] is False
    assert strip_manifest['cameras'] == list(CAMERAS) and strip_manifest['size'] == [1440,320]
    assert len(strip_manifest['frames']) == 199
    strip_rows = {f['raw']: f for f in strip_manifest['frames']}
    dependencies = dependency_identity()
    identity = dict(checkpoint_sha256=CHECKPOINT_SHA, views_sha256=sha(view_path),
                    strip_manifest_sha256=sha(strips/'manifest.json'),
                    selected_sha256=sha(UPSTREAM/'extension40/selected.json'),
                    preprocessing='public PIL bilinear resize 480x320->832x555; center crop x0,y38,832x480',
                    preprocessing_runner_sha256=sha(Path(__file__)), **dependencies)
    rows = []
    # Integer resize shapes and half-pixel resampling affine are both recorded.
    sx, sy = 832/480, 555/320
    affine = np.array([[sx,0,(sx-1)/2], [0,sy,(sy-1)/2-38], [0,0,1.]])
    conventional = np.array([[sx,0,0],[0,sy,-38],[0,0,1.]])
    for raw in range(199):
        sr = strip_rows[raw]
        strip_path = strips/sr['file']
        assert sha(strip_path) == sr['sha256']
        with Image.open(strip_path) as f:
            strip = f.convert('RGB')
        assert strip.size == (1440,320)
        for index, camera in enumerate(CAMERAS):
            v = by_key[raw,camera]
            assert (v['W'],v['H']) == (480,320)
            actual_path = Path(v['image'])
            assert sha(actual_path) == v['sha256'] == v['input_sha256']['image']
            with Image.open(actual_path) as f:
                actual = f.convert('RGB')
            assert actual.size == (480,320)
            native = strip.crop((index*480,0,(index+1)*480,320))
            assert rgb_sha(actual) != rgb_sha(native)
            source, condition = processed(actual), processed(native)
            # Every prepared image is compared against the actual released transform.
            verify_native(actual,source)
            verify_native(native,condition)
            src = save_checked(source,ROOT/'prepared/keep'/camera/'source'/f'raw{raw:03}.png')
            cond = save_checked(condition,ROOT/'prepared/keep'/camera/'condition'/f'raw{raw:03}.png')
            assert src['rgb_sha256'] != cond['rgb_sha256']
            K = np.asarray(v['K'], dtype=float)
            pose = np.asarray(v['T_source_world_from_camera'],dtype=float)
            assert pose.shape == (4,4) and np.isfinite(pose).all()
            assert np.max(np.abs(pose[:3,:3].T@pose[:3,:3]-np.eye(3))) < 1e-6
            rows.append(dict(raw=raw,camera=camera,source=src,condition=cond,
                reference_original_path=str(actual_path),reference_original_sha256=v['sha256'],
                native_strip_path=str(strip_path),native_strip_sha256=sr['sha256'],
                native_strip_crop_xyxy=[index*480,0,(index+1)*480,320],
                native_condition_rgb_sha256=rgb_sha(native),native_reference_rgb_sha256=rgb_sha(actual),
                timestamp_s=v['timestamp_s'],model_timestamp=v['model_timestamp'],
                source_timestamp_s=v['timestamp_s'],condition_timestamp_s=v['timestamp_s'],
                K_native=v['K'],K_processed_pixel_center=(affine@K).tolist(),
                K_processed_conventional=(conventional@K).tolist(),
                pixel_resampling_affine=affine.tolist(),
                T_source_world_from_camera=pose.tolist(),T_target_world_from_camera=pose.tolist(),
                source_target_pose_max_error=0.0,lateral_offset_m=0.0,
                native_preprocess_max_tensor_error=0.0))
        if raw % 10 == 0:
            write(ROOT/'cpu_state.json',dict(status='PREPARING_KEEP',time=now(),raw_done=raw,rows=len(rows)))
        if raw == 120:
            make_pair('CAM_FRONT',0,120,rows,object_sha(identity),
                      ROOT/'pairs/keep/CAM_FRONT/w000_120.json')
            if (ROOT/'run_route.py').exists():
                register_spec('recam_smoke',[ENV_PYTHON,ROOT/'run_route.py','smoke'],
                              'recam/checks/smoke_passed.json')
    rows.sort(key=lambda r:(CAMERAS.index(r['camera']),r['raw']))
    for camera in CAMERAS:
        part = [r for r in rows if r['camera'] == camera]
        assert np.all(np.diff([r['timestamp_s'] for r in part]) > 0)
        # Actual exposures retain their timestamps; display/sampling labels are 10 Hz.
        assert np.max(np.abs(np.diff([r['timestamp_s'] for r in part])-.1)) < .01
    prepared_id = object_sha(identity)
    write(ROOT/'prepared/keep/manifest.json',dict(identity=identity,prepared_identity=prepared_id,
        rows=rows,frame_count=597,raw_count=199,cameras=CAMERAS,fps=10,
        physical_offset_m=0.0,no_training_updates=True,all_native_preprocess_tensor_errors_zero=True,
        acquisition='same-camera rectified references; split selected checkpoint strips',
        hardware=hardware(),created=now()))
    pairs=[]
    for camera in CAMERAS:
        for start,end in WINDOWS:
            pairs.append(make_pair(camera,start,end,rows,prepared_id,
                         ROOT/'pairs/keep'/camera/f'w{start:03}_{end:03}.json'))
    contract = dict(version=1,route='keep',status='CPU_READY_GPU_SMOKE_PENDING',
        prepared_manifest=str(ROOT/'prepared/keep/manifest.json'),
        prepared_manifest_sha256=sha(ROOT/'prepared/keep/manifest.json'),prepared_identity=prepared_id,
        checkpoint_sha256=CHECKPOINT_SHA,formal_steps=50,seed=0,offset_m=0.0,fps=10,
        cameras=CAMERAS,raw_count_per_camera=199,total_merged_frames=597,
        windows=[list(w) for w in WINDOWS],native_inference_frames=726,
        overlap_raw=[78,120],overlap_frames=43,
        merge=dict(policy='fixed hard cut; no averaging or color blending',
                   first_window_keep=[0,98],second_window_keep=[99,198],cut_between_raw=[98,99]),
        zero_offset_training_support='public checkpoint discrete training offsets are -2,-1,+1,+2 metres; zero is out of distribution',
        pairs=pairs,dependencies=dependencies,no_training_updates=True,created=now())
    write(ROOT/'keep_contract.json',contract)
    register_spec('recam_smoke',[ENV_PYTHON,ROOT/'run_route.py','smoke'],
                  'recam/checks/smoke_passed.json')
    for camera, name in (('CAM_FRONT','front'),('CAM_FRONT_LEFT','left'),('CAM_FRONT_RIGHT','right')):
        register_spec('recam_keep_'+name,[ENV_PYTHON,ROOT/'run_route.py','keep','--camera',camera],
                      'recam/merged/keep/'+camera+'/complete.json')
    write(ROOT/'cpu_state.json',dict(status='KEEP_CPU_READY',time=now(),pairs=len(pairs),rows=len(rows),
                                   contract_sha256=sha(ROOT/'keep_contract.json')))
    print('KEEP_CPU_READY',json.dumps(dict(pairs=len(pairs),rows=len(rows))),flush=True)


if __name__ == '__main__':
    import json
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
