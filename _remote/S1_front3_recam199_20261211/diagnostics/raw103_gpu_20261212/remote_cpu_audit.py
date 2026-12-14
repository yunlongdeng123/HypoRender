
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone, timedelta
from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile

import numpy as np
from PIL import Image

root = Path('/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211')
qroot = root / 'qwen'
run = qroot / 'run'
stages = 'native_actor qwen_raw_actor qwen_registered native_delete static_only a20_only qwen_composite recam_first recam_second'.split()
show = (100, 101, 102, 103, 104, 105)
raws = list(range(98, 107))
actor_roi = (201, 202, 272, 234)
road_roi = (195, 245, 280, 280)
display_roi = (179, 165, 296, 249)
output = {}

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as s:
        for b in iter(lambda: s.read(1 << 20), b''):
            result.update(b)
    return result.hexdigest()

def load(path, mode):
    with Image.open(path) as image:
        return np.array(image.convert(mode))

def compare(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())

def bbox(box):
    l, t, r, b = box
    return round(l*832/480), round(t*555/320-38), round(r*832/480), round(b*555/320-38)

def processed(rgb):
    return np.asarray(Image.fromarray(rgb).resize((832,555), Image.Resampling.BILINEAR).crop((0,38,832,518)))

def crop(array, box):
    x0, y0, x1, y1 = box
    return array[y0:y1, x0:x1]

def picture(stage, raw, array, box):
    if raw not in show:
        return
    file = io.BytesIO()
    Image.fromarray(crop(array,box)).save(file, format='PNG', compress_level=5)
    output[f'crops/{stage}/raw{raw:03d}.png'] = file.getvalue()

def composer():
    sys.path.insert(0, str(qroot))
    import pipeline as q
    target = qroot / 'adapted_scene'
    adaptation = read(qroot/'compositor_source_adaptation.json')
    for name, spec in adaptation['files'].items():
        assert sha(target/name) == spec['adapted_sha256']
    sys.path.insert(0, str(target))
    p = q.module('publish', target/'publish.py')
    p.ROOT = qroot
    p.S1 = q.NATIVE
    p.LAYERS = qroot/'layers'
    p.OLD = qroot/'no_old_predictions_allowed'
    import contour_environment

    def native_environment(raw):
        with np.load(qroot/f'layers/{raw:03d}/layers_float32.npz', allow_pickle=False) as z:
            env = z['environment_rgb'].transpose(1,2,0).copy()
        return env, np.zeros(env.shape[:2],dtype=bool)

    contour_environment.sample = native_environment
    return q, p

def render(p, z, native, actor, old, static, delta):
    support = np.where(z['owner0_alpha'][0,...,None] > 0, delta, 0)
    z = dict(z)
    z['owner0_rgb'] = z['owner0_rgb'].astype('f8') + support.transpose(2,0,1)
    captured = {}
    previous = p.png
    p.png = lambda path, rgb: captured.__setitem__(path.name, p.disp(rgb))
    try:
        p.per_view(z, old, actor, static+support, delta, None, None,
                   'remove_a9', Path('/tmp/raw103_cpu_in_memory'), native, new_policy=True)
    finally:
        p.png = previous
    return captured['remove_a9.png'], captured['remove_a9_fixed.png']

def load_window(name, start, end):
    proof = read(root/f'recam/runs/delete_a9_qwen/CAM_FRONT/{name}/complete.json')
    assert proof['identity']['steps'] == 50 and proof['identity']['route'] == 'delete_a9_qwen'
    assert [proof['identity'][k] for k in ('raw_start','raw_end')] == [start,end]
    return {v['raw']: v for v in proof['frames']}

def qwen_receipt(raw, job, proven, reference):
    path = run/job['output']
    info = read(path.with_suffix('.json'))
    call = info['effective_call']
    assert info['status'] == 'prediction_complete'
    assert call['seed'] == 42 and call['num_inference_steps'] == 40
    assert call['ordered_images'] == [dict(role='current_geometry',path=job['primary']),
                                       dict(role='fixed_appearance',path=reference)]
    assert not call['history_candidates']
    assert sha(path) == proven['prediction_sha256'][job['layer']]
    assert sha(run/job['primary']) == proven['layer_processing'][job['layer']]['primary_sha256']
    return path

def main():
    q, p = composer()
    m = read(run/'manifest.json')
    assert m['checkpoint_sha256'] == q.EXPECTED and m['history_disabled']
    audit = read(qroot/'input_audit_35k_final.json')
    contract = read(root/'recam/prepared/delete_a9_qwen/manifest.json')
    merged = read(root/'recam/merged/delete_a9_qwen/CAM_FRONT/complete.json')
    windows = [load_window('w000_120_steps50',0,120), load_window('w078_198_steps50',78,198)]
    frames = {}
    per_stage = {}
    reference_hashes = {k:sha(run/path) for k,path in m['references'].items()}
    assert reference_hashes == audit['fixed_reference_sha256']
    stages = ('native_delete','static_only','a20_only','qwen_composite','qwen_fixed_alpha',
              'recam_input','recam_first','recam_second','recam_final')
    for raw in raws:
        native = qroot/f'layers/{raw:03d}'
        assets = run/f'assets/{raw:03d}'
        base = run/f'exports/C/{raw:03d}'
        prov = read(base/'provenance.json')
        assert prov['checkpoint_sha256'] == q.EXPECTED and prov['raw'] == raw
        assert not prov['old_generated_RGB_reused'] and not prov['raw119_anchor_bypass']
        assert sha(native/'layers_float32.npz') == prov['source_layers_sha256']
        for name in ('delete_a9.png','a20.png','delete_a9_fixed_alpha.png'):
            assert sha(base/name) == prov['output_sha256'][name]
        assert audit['rows'][raw]['delete_a9_sha256'] == prov['output_sha256']['delete_a9.png']
        jobs = {j['layer']:j for j in m['jobs'] if j['raw'] == raw}
        assert set(jobs) == {'static','a20'}
        predicted = {layer:qwen_receipt(raw, j, prov, m['references'][layer]) for layer,j in jobs.items()}
        native_actor = p.checked_rgba(assets/'native_a20_rgba.png')
        from motion_proj.worldsim_v9.native_reference_composition import _vehicle_module
        path_policy = read(assets/'original_object_postprocess.json')
        v, vpath = _vehicle_module(q.DUAL, path_policy)
        prediction = v.rgba(predicted['a20'])
        cutout, matte = v.cutout(prediction)
        actor, actor_proof = q.register(run,raw)
        assert np.array_equal(actor, p.checked_rgba(base/'a20.png'))
        assert actor_proof == prov['actor'] and matte == actor_proof['matte']
        assert actor_proof['source_layer'] == 'a20'
        delta = p.road.aligned_delta(load(predicted['static'],'RGB'), load(assets/'static_model.png','RGB'), (480,320))
        static = p.road.rgb8(native/'static.png').astype('f8') / 255.
        with np.load(native/'layers_float32.npz',allow_pickle=False) as z:
            z = {k:z[k] for k in z.files}
        full, fixed = render(p,z,native,actor,native_actor,static,delta)
        native_only, _ = render(p,z,native,native_actor,native_actor,static,np.zeros_like(delta))
        static_only, _ = render(p,z,native,native_actor,native_actor,static,delta)
        actor_only, _ = render(p,z,native,actor,native_actor,static,np.zeros_like(delta))
        assert np.array_equal(full,load(base/'delete_a9.png','RGB'))
        assert np.array_equal(fixed,load(base/'delete_a9_fixed_alpha.png','RGB'))
        assert np.array_equal(native_only,load(native/'delete_a9.png','RGB'))
        edited = contract['rows'][raw]
        assert edited['source']==edited['condition'] and edited['qwen_composite_sha256']==prov['output_sha256']['delete_a9.png']
        inp = load(Path(edited['source']['path']),'RGB')
        assert sha(Path(edited['source']['path']))==edited['source']['sha256']
        assert np.array_equal(processed(full), inp)
        recam = []
        for w in windows:
            row = w[raw]
            path = Path(row['path'])
            assert sha(path) == row['sha256']
            rgb = load(path,'RGB')
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == row['rgb_sha256']
            recam.append(rgb)
        donor = 0 if raw<=98 else 1
        chosen = merged['rows'][raw]
        assert chosen['donor_index']==windows[donor][raw]['index']
        assert chosen['frame_sha256']==windows[donor][raw]['sha256']
        assert chosen['frame_rgb_sha256']==windows[donor][raw]['rgb_sha256']
        for name, image in (
            ('native_actor',native_actor),('qwen_raw_actor',prediction),('qwen_registered',actor),
            ('native_delete',native_only),('static_only',static_only),('a20_only',actor_only),
            ('qwen_composite',full)):
            picture(name,raw,image,display_roi)
        picture('recam_first',raw,recam[0],bbox(display_roi))
        picture('recam_second',raw,recam[1],bbox(display_roi))
        images = [processed(native_only),processed(static_only),processed(actor_only),
                  processed(full),processed(fixed),inp,*recam,recam[donor]]
        per_stage[raw] = dict(zip(stages, images))
        patch = lambda a: crop(a,actor_roi)
        frames[raw] = dict(
            qwen_raw_actor=v.appearance(prediction), qwen_cutout_actor=v.appearance(cutout),
            qwen_registered_actor=v.appearance(actor), native_actor=v.appearance(native_actor),
            qwen_raw_alpha_mask_difference_count=int(np.count_nonzero(prediction[...,3]!=cutout[...,3])),
            qwen_raw_alpha_mask_max_delta=int(np.abs(prediction[...,3].astype('i2')-cutout[...,3].astype('i2')).max()),
            fixed_replay_pixel_error=0, full_replay_pixel_error=0, native_replay_pixel_error=0,
            a20_matte_mode=matte['mode'], registration_fit_after_px=actor_proof['registration']['fit_after_px'],
            registration_scale=actor_proof['scale'], registration_shift=actor_proof['shift'],
            raw_actor_sha256=prov['prediction_sha256']['a20'], static_prediction_sha256=prov['prediction_sha256']['static'],
            qwen_composite_sha256=prov['output_sha256']['delete_a9.png'],
            recam_input_rgb_sha256=edited['source']['rgb_sha256'], recam_donor_window=chosen['donor_window'],
            recam_donor_index=chosen['donor_index'])

    transitions = {}
    for raw in raws[1:]:
        current = per_stage[raw]
        previous = per_stage[raw-1]
        transitions[raw] = {
            stage: dict(rear_roi=compare(crop(previous[stage],bbox(actor_roi)),crop(current[stage],bbox(actor_roi))),
                        road_roi=compare(crop(previous[stage],bbox(road_roi)),crop(current[stage],bbox(road_roi))),
                        full=compare(previous[stage],current[stage]))
            for stage in current
        }
    proof = dict(
       checkpoint_sha256=q.EXPECTED, raw_frames=raws, comparison_raws=show,
       checked_at_sgt=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
       roi_480x320={'rear':actor_roi,'road':road_roi,'display':display_roi},
       roi_832x480={'rear':bbox(actor_roi),'road':bbox(road_roi),'display':bbox(display_roi)},
       scale='RGB MAE in 8-bit levels; fixed image-coordinate ROIs after the released resize/crop',
       comparator=dict(serial_CPU_replay=True, baseline_exact_frames=len(raws), native_exact_frames=len(raws),
                       fixed_alpha_exact_frames=len(raws), edited_source_condition_exact_frames=len(raws),
                       model_forward_calls=0, checkpoint_reads=0, production_writes=0),
       qwen_steps=m['num_inference_steps'], qwen_seed=m['seed'], fixed_references=reference_hashes,
       recam_windows=[[0,120],[78,198]], cut_between=[98,99],
       audit_script_sha256=CODE_SHA, frames=frames, transitions=transitions)
    output['evidence.json'] = (json.dumps(proof,indent=2,allow_nan=False)+'\n').encode()
    return output

if __name__ == '__main__':
    with redirect_stdout(sys.stderr):
        files = main()
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
        for name, payload in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info,io.BytesIO(payload))
