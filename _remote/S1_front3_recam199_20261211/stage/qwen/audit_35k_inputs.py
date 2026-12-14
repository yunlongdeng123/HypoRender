"""Reproduce both Qwen inputs from the current 35K native layers, on CPU."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from export_layers import EXPECTED, HERE, SOURCE, disp, read, rgb, sha, write


def image_matches(path, array):
    with Image.open(path) as image:
        assert np.array_equal(np.asarray(image), array), path


def recreate_input(asset, layer_folder, source, mapping):
    with np.load(layer_folder / 'layers_float32.npz', allow_pickle=False) as arrays:
        static = disp(rgb(arrays['owner0_rgb'] + (1 - arrays['owner0_alpha']) * arrays['environment_rgb']))
        alpha = arrays['owner21_alpha'][0]
        color = np.divide(rgb(arrays['owner21_rgb']), alpha[..., None],
                          out=np.zeros((320, 480, 3), 'f4'), where=alpha[..., None] > 0)
        a20 = np.dstack([disp(color), disp(alpha)])
        joint = disp(rgb(arrays['joint_rgb']))
    with Image.open(source) as strip:
        original = np.asarray(strip.convert('RGB').crop((480, 0, 960, 320)))
        assert np.array_equal(joint, original), source
    image_matches(layer_folder / 'joint.png', joint)
    image_matches(layer_folder / 'static.png', static)
    image_matches(asset / 'static_model.png', np.asarray(Image.fromarray(static).resize(
        (1536, 1024), Image.Resampling.LANCZOS)))
    image_matches(asset / 'native_a20_rgba.png', a20)
    actor = Image.fromarray(a20)
    if mapping['branch'] == 'roi':
        x0, y0, x1, y1 = actor.getchannel('A').getbbox()
        k = min(160, max(1, math.ceil(max((x1 - x0) / 3, (y1 - y0) / 2) * 1.5)))
        w, h = 3 * k, 2 * k
        x = int(np.clip(round((x0 + x1 - w) / 2), 0, 480 - w))
        y = int(np.clip(round((y0 + y1 - h) / 2), 0, 320 - h))
        assert mapping['roi']['crop_xywh'] == [x, y, w, h]
        actor = actor.crop((x, y, x + w, y + h)).resize((480, 320), Image.Resampling.LANCZOS)
    else:
        assert mapping['branch'] == 'a20' and mapping['roi'] is None
    image_matches(asset / 'a20_model.png', np.asarray(actor))


def verify_calls(run, manifest, row, job, reference_sha):
    raw = row['raw']
    layer = job['layer']
    primary = f'assets/{raw:03}/{layer}_model.png'
    assert job['group'] == 'C' and job['window'] == 'front199' and job['primary'] == primary and not job['bypass']
    binding = job['new_source_binding']
    assert binding['checkpoint_sha256'] == EXPECTED and binding['primary_sha256'] == sha(run / primary)
    assert binding['fixed_reference_sha256'] == reference_sha[layer]
    assert all(binding[key] == value for key, value in manifest['new_source_binding'][str(raw)].items())
    prediction = run / job['output']
    record = prediction.with_suffix('.json')
    if not record.is_file():
        return None
    result = read(record)
    assert result['status'] == 'prediction_complete' and result['job'] == job, record
    call = result['effective_call']
    assert call['job'] == job and call['prompt'] == job['prompt']
    assert call['ordered_images'] == [dict(role='current_geometry', path=primary),
                                     dict(role='fixed_appearance', path=manifest['references'][layer])]
    assert not call['history_candidates']
    for key in ('seed', 'num_inference_steps', 'sampling', 'model_recipe'):
        assert call[key] == manifest[key], (record, key)
    with Image.open(prediction) as image:
        image.load()
        assert list(image.size) == call['actual_image_metadata'][0]['size']
    return dict(call_sha256=sha(record), prediction_sha256=sha(prediction),
                model_inference_this_run=result.get('generated_here', True))


def audit(complete):
    started = time.monotonic()
    selected_path = SOURCE / 'extension40/selected.json'
    selected = read(selected_path)
    checkpoint = Path(selected['checkpoint'])
    assert selected['step'] == 35000 and selected['sha256'] == sha(checkpoint) == EXPECTED
    assert read(checkpoint.with_suffix('.pt.json'))['step'] == 35000
    selected_sha = sha(selected_path)
    layers = read(HERE / 'layers_full_complete.json')
    run = HERE / 'run'
    manifest = read(run / 'manifest.json')
    assert layers['checkpoint_sha256'] == manifest['checkpoint_sha256'] == EXPECTED
    assert layers['frames'] == manifest['frame_ids'] == list(range(199))
    assert manifest['old_predictions_reused'] == 0 and not manifest['old_119_anchor_bypass']
    assert manifest['history_disabled'] and not manifest['contains_observed_rgb']
    assert manifest['seed'] == 42 and manifest['num_inference_steps'] == 40

    original = HERE.parents[1] / 'S1_fixed_reference_108_complete_20261205/run'
    frozen = read(original / 'manifest.json')
    references = {layer: sha(run / path) for layer, path in manifest['references'].items()}
    assert references == {layer: sha(original / path) for layer, path in frozen['references'].items()}
    jobs = {(job['raw'], job['layer']): job for job in manifest['jobs']}
    assert len(manifest['jobs']) == len(jobs) == 398
    receipts = []
    coverage = Counter()
    handoff_path = HERE / 'yield_receipt.json'
    if handoff_path.is_file():
        handoff = read(handoff_path)
        assert handoff['checkpoint_sha256'] == EXPECTED and handoff['previous_batch_saved']
        saved = {(item['raw'], item['layer']): item for item in handoff['saved_predictions']}
        assert len(saved) == handoff['completed_predictions']
    else:
        saved = {}

    for raw, row in enumerate(layers['rows']):
        layer_folder = HERE / f'layers/{raw:03}'
        receipt = layer_folder / 'receipt.json'
        assert row == read(receipt) and row['raw'] == raw and row['camera'] == 'CAM_FRONT'
        assert row['checkpoint_sha256'] == EXPECTED and row['selected_sha256'] == selected_sha
        assert not row['contains_observed_rgb'] and not row['raw119_old_anchor_bypass']
        source = SOURCE / f'extension40/media/step_035000/raw{raw:03}.png'
        assert sha(source) == row['golden_sha256']
        asset = run / f'assets/{raw:03}'
        mapping = read(asset / 'input_mapping.json')
        assert mapping['raw'] == raw and not mapping['raw119_anchor_bypass']
        actual_binding = dict(layer_receipt_sha256=sha(receipt), native_layers_sha256=sha(layer_folder/'layers_float32.npz'),
                              mapping_sha256=sha(asset/'input_mapping.json'), policy_sha256=sha(asset/'original_object_postprocess.json'))
        assert actual_binding == manifest['new_source_binding'][str(raw)]
        assert actual_binding['native_layers_sha256'] == row['files']['layers_float32.npz']
        recreate_input(asset, layer_folder, source, mapping)
        current = {}
        for name in ('static', 'a20'):
            job = jobs[raw, name]
            check = verify_calls(run, manifest, row, job, references)
            info = dict(primary_sha256=job['new_source_binding']['primary_sha256'])
            if check:
                info.update(check)
                coverage['verified_model_calls'] += 1
                coverage['current_35k_smoke_calls_reused'] += int(not check['model_inference_this_run'])
            previous = saved.get((raw, name))
            if previous:
                assert check and check['prediction_sha256'] == previous['prediction_sha256']
                assert check['call_sha256'] == previous['record_sha256']
                coverage['handoff_preserved_predictions'] += 1
            current[name] = info

        provenance_path = run / f'exports/C/{raw:03}/provenance.json'
        composite = None
        if provenance_path.is_file():
            provenance = read(provenance_path)
            assert provenance['checkpoint_sha256'] == EXPECTED and provenance['raw'] == raw
            assert provenance['native_float_compositor'] and not provenance['contains_observed_rgb']
            assert not provenance['raw119_anchor_bypass'] and not provenance['old_generated_RGB_reused']
            for name in current:
                assert provenance['prediction_sha256'][name] == current[name]['prediction_sha256']
                candidate = provenance['layer_processing'][name]
                assert candidate['primary_sha256'] == current[name]['primary_sha256']
                assert candidate['fixed_reference_sha256'] == references[name] and candidate['native_source'] == 'new35K'
            composite = sha(provenance_path.parent / 'delete_a9.png')
            assert composite == provenance['output_sha256']['delete_a9.png']
            coverage['verified_composites'] += 1
        receipts.append(dict(raw=raw, native_front_sha256=sha(layer_folder/'joint.png'), model_inputs=current,
                             delete_a9_sha256=composite, actor_input_branch=mapping['branch']))

    if complete:
        assert coverage['verified_model_calls'] == 398 and coverage['verified_composites'] == 199, coverage
    assert coverage['handoff_preserved_predictions'] == len(saved)
    proof = dict(status='PASSED', checkpoint_step=35000, checkpoint=str(checkpoint), checkpoint_sha256=EXPECTED,
                 native_front_playback_pixel_error=0, audited_frames=199, reproduced_current_inputs=398,
                 source_manifest_sha256=sha(run/'manifest.json'), fixed_reference_sha256=references,
                 old_prediction_reuse=0, manual_anchor_bypass=0, **coverage, rows=receipts,
                 captured_at_sgt=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                 audit_elapsed_s=time.monotonic()-started)
    write(HERE / ('input_audit_35k_final.json' if complete else 'input_audit_35k.json'), proof)
    print({k: v for k, v in proof.items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--complete', action='store_true')
    audit(parser.parse_args().complete)
