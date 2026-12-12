"""Scene-065 35K fixed-reference road probe. Run in the drivingeditor environment.

  python -Bu gpu_eval/qwen_probe.py run PROBE_OUT NEW_OUT --cases delete_a3 --replay
  python -Bu gpu_eval/qwen_probe.py prepare PROBE_OUT NEW_OUT --cases delete_a3 a9_3 both_5 E5_042
  python -Bu gpu_eval/qwen_probe.py infer NEW_OUT
  python -Bu gpu_eval/qwen_probe.py compose NEW_OUT
  python -Bu gpu_eval/qwen_probe.py replay NEW_OUT
  python -Bu gpu_eval/qwen_probe.py verify NEW_OUT

The parent queue owns GPU scheduling. Only infer, run and replay can run Qwen.
PROBE_OUT is the existing gpu_sequence.py probe output containing complete.json.
All files remain beside the new run. Existing 35K donors and scripts are read-only.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scene import J, NAMES, R, ROOT, SHA, World, read, save, sha
from gpu_sequence import PLAN, ROAD, load_inputs
from appearance import load_road
from qwen_surface import require, rgb8, aligned_delta, compose

SOURCE = R/'qwen/run'
MODEL = Path('/root/autodl-tmp/models/Qwen/Qwen-Image-2.1')
QPY = Path('/root/autodl-tmp/envs/qwen-image21/bin/python')
CODE = J/'S1_fixed_reference_108_complete_20261205/code'
FROZEN = '15a371f7895ce54f0b10f96ea46798ab8e37c0f0a7a8fbf340d8765160e32242'
FIXED = 'b9a249f51d285eb418f61879798a5cb40ed7b57ec929ab19ac72e0ba83a51f5e'
CASES = dict(delete_a3=('a3',), a9_3=('a9',), both_5=('a9', 'a20'), E4_048=('a9', 'a20'),
             E5_042=('a9', 'a20', 'a3'))
RAW = 70
RESIZE = getattr(Image, 'Resampling', Image).LANCZOS


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB')).copy()


def png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    with Image.open(path) as im:
        require(np.array_equal(np.asarray(im), array), 'PNG roundtrip '+str(path))


def pixel_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def inputs(probe, cases):
    plan = load_inputs()
    index = read(probe/'complete.json')
    require(index['mode'] == 'probe' and index['restored'] and index['checkpoint'] == SHA
            and index['plan_sha256'] == PLAN and index['road_sha256'] == ROAD
            and index['anchor_raw'] == RAW and index['max_closure_error'] < 1e-5
            and index['optimizer_updates'] == 0, 'Wrong 35K probe output')
    require(all(index['owner_codes'][k] == tag for k, tag in NAMES.items()), 'Owner mapping')
    world = World(plan['source'])
    records = {r['key']: r for r in plan['records']}
    receipts = {}
    for key in ['base'] + list(cases):
        path = probe/key/'receipt.json'
        require(sha(path) == index['receipts'][key], 'Stale receipt for '+key)
        receipt = read(path)
        row = records[key]
        require(not row['contacts'] and row['request'] == receipt['request']
                and receipt['key'] == key and receipt['checkpoint'] == SHA
                and receipt['anchor_raw'] == RAW and receipt['plan_sha256'] == PLAN,
                'Contact or unexpected state for '+key)
        receipts[key] = (receipt, world.compile(**row['request']))
    return receipts


def load_frame(probe, key, receipts):
    receipt, q = receipts[key]
    folder = probe/key
    meta = receipt['views']['front']

    def file(name):
        path = folder/('front_'+name)
        require(sha(path) == receipt['files'][path.name], 'Source bytes changed '+str(path))
        return path

    def arrays(name, hashes):
        with np.load(file(name), allow_pickle=False) as z:
            values = {k: z[k] for k in z.files}
        require(all(np.isfinite(arr).all() and pixel_sha(arr) == hashes[k]
                    for k, arr in values.items()), 'Source array check: '+key+'/'+name)
        return values

    g = arrays('geometry.npz', meta['hashes'])
    l = arrays('layers.npz', meta['layers']['hashes'])
    native, static = rgb(file('native.png')), rgb(file('static.png'))
    require(native.shape == static.shape == (320, 480, 3)
            and np.array_equal(native, rgb8(l['rgb_linear']))
            and np.array_equal(static, rgb8(l['static_rgb'])), 'Native layer/RGB mismatch')
    independent = l['static_premul']+(1-l['static_alpha'][..., None])*l['env']
    require(np.max(abs(independent-l['static_rgb'])) < 1e-6
            and np.array_equal(rgb8(independent), static), 'Static layer uses a foreign donor')
    joint = l['environment'] + l['other']
    for name in ('static', 'a9', 'a20', 'a3'):
        joint += l[name+'_contribution']
        if name != 'static' and name not in q['roster']:
            require(not any(l[name+'_'+k].any() for k in
                            ('premul', 'alpha', 'visible', 'depth', 'contribution'))
                    and not np.any(g['owner'] == NAMES[name]), 'Removed actor survived')
    require(np.max(abs(joint-l['rgb_linear'])) < 1e-5, 'Visible contributions failed to close')
    return g, l, native, static


def recipe():
    # This is the exact 398-call manifest audited by qwen_35k_inputs_final.json.
    require(sha(SOURCE/'manifest.json') == FROZEN, 'Frozen 35K manifest changed')
    prior = read(SOURCE/'manifest.json')
    ref = SOURCE/prior['references']['static']
    selected = [j for j in prior['jobs'] if j['raw'] == RAW and j['layer'] == 'static']
    require(len(selected) == 1 and selected[0]['group'] == 'C' and not selected[0]['bypass']
            and prior['checkpoint_sha256'] == SHA and prior['seed'] == 42
            and prior['num_inference_steps'] == 40 and prior['history_disabled']
            and sha(ref) == FIXED, 'Unexpected fixed appearance recipe')
    return prior, selected[0], ref


def build_manifest(probe, cases, receipts, out, prior, template, ref):
    m = {k: copy.deepcopy(prior[k]) for k in ('seed', 'num_inference_steps', 'sampling', 'model_recipe')}
    m.update(checkpoint_sha256=SHA, history_disabled=True, compose_after_prediction=False,
             references={'static': 'fixed_road.png'}, jobs=[])
    shutil.copyfile(ref, out/'fixed_road.png')
    for key in cases:
        _, _, _, static = load_frame(probe, key, receipts)
        dest = out/'assets'/key/'static_model.png'
        png(dest, np.asarray(Image.fromarray(static).resize((1536, 1024), RESIZE)))
        # The world timestamp belongs to the simulation; raw070 is the common S1 anchor.
        job = copy.deepcopy(template)
        job.update(window=key, primary=dest.relative_to(out).as_posix(),
                   output='predictions/'+key+'/static.png', bypass=None,
                   new_source_binding=dict(checkpoint_sha256=SHA, plan_sha256=PLAN,
                      state_key=key, timestamp=receipts[key][0]['timestamp'],
                      layer_receipt_sha256=sha(probe/key/'receipt.json'),
                      native_layers_sha256=sha(probe/key/'front_layers.npz'),
                      primary_sha256=sha(dest), fixed_reference_sha256=FIXED))
        m['jobs'].append(job)
    return m


def prepare(probe, out, cases):
    cases = list(cases)
    require(cases and len(set(cases)) == len(cases) and set(cases) <= CASES.keys(), 'Unknown case')
    sources = inputs(probe, cases)
    prior, template, ref = recipe()
    out.mkdir(exist_ok=False, parents=True)
    manifest = build_manifest(probe, cases, sources, out, prior, template, ref)
    save(out/'manifest.json', manifest)
    save(out/'binding.json', dict(probe=str(probe), probe_complete_sha256=sha(probe/'complete.json'),
         cases=cases, checkpoint=SHA, original_manifest=FROZEN, fixed_reference=FIXED,
         manifest_sha256=sha(out/'manifest.json'), code={p.name: sha(p) for p in
            [HERE/'qwen_probe.py', HERE/'qwen_surface.py', ROOT/'road_patch.py', ROOT/'scene.py']},
         missing_reference={'front_right': 'No fixed road reference from the same sensor; native only'},
         method='original C static two-image call on the edited scene, no actor diffusion',
         original_actor_predictions_reused=False, optimizer_updates=0))
    print('QWEN_PREPARED', cases, out, flush=True)


def verify_inputs(out):
    b = read(out/'binding.json')
    probe = Path(b['probe'])
    for name, digest in b['code'].items():
        require(sha((HERE if name.startswith('qwen_') else ROOT)/name) == digest,
                'Probe implementation changed: '+name)
    require(sha(probe/'complete.json') == b['probe_complete_sha256']
            and sha(out/'manifest.json') == b['manifest_sha256'] and sha(out/'fixed_road.png') == FIXED,
            'Input binding changed')
    prior, template, _ = recipe()
    manifest = read(out/'manifest.json')
    require([j['window'] for j in manifest['jobs']] == b['cases']
            and all(manifest[k] == prior[k] for k in ('seed','num_inference_steps','sampling','model_recipe')),
            'Original sampling options changed')
    sources = inputs(probe, b['cases'])
    for job in manifest['jobs']:
        key = job['window']
        _, _, _, static = load_frame(probe, key, sources)
        primary = out/job['primary']
        require(job['group'] == 'C' and job['raw'] == RAW and job['layer'] == 'static'
                and job['prompt'] == template['prompt'] and job['bypass'] is None
                and job['new_source_binding']['layer_receipt_sha256'] == sha(probe/key/'receipt.json')
                and job['new_source_binding']['primary_sha256'] == sha(primary)
                and np.array_equal(rgb(primary), np.asarray(Image.fromarray(static).resize((1536,1024), RESIZE))),
                'Cross-state input mismatch '+key)
    return probe, manifest, sources


def verify_model(rehash):
    record = MODEL/'download_receipt_20261201.json'
    frozen = read(R/'qwen/source_integrity.json')
    require(frozen['passed'] and frozen['checkpoint_sha256'] == SHA
            and sha(record) == frozen['model_receipt_sha256'], 'Unverified model receipt')
    known = {f['file']: f for f in frozen['files']}
    files = read(record)['files']
    require(files and len(known) == len(files), 'Missing model files')
    for f in files:
        p = Path(f['path'])
        row = known[f['file']]
        require(p.stat().st_size == row['bytes'] == f['bytes'] and
                row['sha256'] == (f.get('verified_sha256') or f.get('sha256')), 'Model file mismatch')
        if rehash:
            require(sha(p) == row['sha256'], 'Model content mismatch '+str(p))
    for path, digest in frozen['source_code'].items():
        require(sha(CODE.parent/path) == digest, 'Prior code mismatch '+path)
    return dict(receipt_sha256=sha(record), model_files=len(files), contents_rehashed=rehash,
                frozen_code_files=len(frozen['source_code']), source_integrity=sha(R/'qwen/source_integrity.json'))


def infer(out, rehash=False):
    _, manifest, _ = verify_inputs(out)
    meta = verify_model(rehash)
    runtime = J/'S1_qwen_probe_20261201'
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [CODE, runtime/'compat', runtime/'runtime'])),
               HF_HUB_OFFLINE='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    cmd = [str(QPY), '-Bu', '-m', 'motion_proj.worldsim_v9.reference_inference', '--run', str(out),
           '--group', 'C', '--limit', str(len(manifest['jobs'])), '--model', str(MODEL),
           '--model-receipt', str(MODEL/'download_receipt_20261201.json'), '--cap-gib', '27']
    save(out/'runtime.json', dict(meta, command=cmd))
    subprocess.run(cmd+['--dry-run'], cwd=out, env=env, check=True)
    subprocess.run(cmd, cwd=out, env=env, check=True)


def prediction(out, manifest, job):
    path = out/job['output']
    rec = read(path.with_suffix('.json'))
    call = rec['effective_call']
    require(rec['status'] == 'prediction_complete' and rec['job'] == job == call['job']
            and rec['num_steps'] == 40 == len(rec['timesteps']) and rec['seconds'] > 0
            and rec['raw_prediction_before_postprocessing'] and not call['history_candidates']
            and call['ordered_images'] == [{'role':'current_geometry','path':job['primary']},
               {'role':'fixed_appearance','path':manifest['references']['static']}]
            and call['prompt'] == job['prompt']
            and all(call[k] == manifest[k] for k in ('seed','num_inference_steps','sampling','model_recipe')),
            'Unexpected prediction '+str(path))
    return rec, rgb(path)


def finish(out):
    probe, manifest, receipts = verify_inputs(out)
    road = load_road(ROOT/'road.npz')
    source = load_frame(probe, 'base', receipts)[0]
    reports = {}
    for job in manifest['jobs']:
        key = job['window']
        rec, pred = prediction(out, manifest, job)
        delta = aligned_delta(pred, rgb(out/job['primary']))
        target, layers, native, static = load_frame(probe, key, receipts)
        states = receipts[key][1]['roster']
        tags = [NAMES[name] for name in CASES[key]]
        images, masks, stats, surface = compose(source, target, layers, states, tags, road, delta)
        dest = out/'results'/key
        images.update(native=native, static=static, static_qwen=rgb8(layers['static_rgb']+delta))
        for name, pixels in images.items():
            png(dest/('front_'+name+'.png'), pixels)
        for name, values in masks.items():
            png(dest/('front_'+name+'.png'), rgb8(values.astype('f')))
        np.savez_compressed(dest/'front_surface.npz', **surface)
        if key == 'delete_a3':
            side = probe/key/'front_right_native.png'
            require(sha(side) == receipts[key][0]['files'][side.name], 'Right native mismatch')
            shutil.copyfile(side, dest/side.name)
        path = out/job['output']
        files = [p for p in dest.iterdir() if p.is_file()] + [path, path.with_suffix('.json')]
        reports[key] = dict(stats=stats, files={p.relative_to(out).as_posix():sha(p) for p in files},
                            seconds=rec['seconds'], steps=rec['num_steps'],
                            peak_reserved_gib=rec['peak_reserved_gib'], primary=sha(out/job['primary']),
                            prediction_sha256=sha(path), predicted_rgb_sha256=pixel_sha(pred),
                            restricted_rgb_sha256=pixel_sha(images['restricted']))
        print('QWEN_COMPOSED', key, stats, flush=True)
    save(out/'complete.json', dict(checkpoint=SHA, source_sha256=sha(out/'binding.json'),
         runtime_sha256=sha(out/'runtime.json'), cases=reports, camera='front', seed=42,
         num_inference_steps=40, calls=len(reports), training_updates=0, human_verdict=None,
         scope='static C; native visible contributions vs road-only restricted candidate',
         right_view_qwen=False, recam=False, quality='pending'))
    return verify(out)


def verify(out):
    _, manifest, _ = verify_inputs(out)
    completed = read(out/'complete.json')
    require(completed['source_sha256'] == sha(out/'binding.json')
            and completed['runtime_sha256'] == sha(out/'runtime.json')
            and completed['calls'] == len(manifest['jobs']), 'Stale completion receipt')
    for j in manifest['jobs']:
        row = completed['cases'][j['window']]
        _, pred = prediction(out, manifest, j)
        require(row['predicted_rgb_sha256'] == pixel_sha(pred)
                and all(sha(out/name) == digest for name, digest in row['files'].items()),
                'Output changed')
    print('QWEN_VERIFIED', list(completed['cases']), flush=True)
    return completed


def replay(out):
    original = verify(out)
    binding = read(out/'binding.json')
    # Replay the leading probe only. Fresh Python, model, input export and sampling.
    key = binding['cases'][0]
    folder = out/'cold'
    prepare(Path(binding['probe']), folder, [key])
    infer(folder)
    again = finish(folder)
    a, b = original['cases'][key], again['cases'][key]
    checks = {k: a[k] == b[k] for k in ('primary','prediction_sha256',
                                      'predicted_rgb_sha256','restricted_rgb_sha256')}
    save(out/'replay.json', dict(state=key, same=checks, cold_steps=b['steps'],
         cold_seconds=b['seconds'], original_receipt=sha(out/'complete.json'),
         replay_receipt=sha(folder/'complete.json')))
    require(all(checks.values()), 'Cold replay diverged '+str(checks))
    print('QWEN_COLD_MATCH', key, checks, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['run','prepare','infer','compose','verify','replay'])
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--cases', nargs='+', choices=list(CASES), default=['delete_a3'])
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--rehash', action='store_true', help='Rehash all local model files before inference')
    args = parser.parse_args()
    require(len(args.paths) == (2 if args.mode in ('run','prepare') else 1), 'Check path arguments')
    out = args.paths[-1].resolve()
    if args.mode in ('run','prepare'):
        prepare(args.paths[0].resolve(), out, args.cases)
    if args.mode in ('run','infer'):
        infer(out, args.rehash)
    if args.mode in ('run','compose'):
        finish(out)
    if args.mode == 'verify':
        verify(out)
    if args.mode == 'replay' or (args.mode == 'run' and args.replay):
        replay(out)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    main()
