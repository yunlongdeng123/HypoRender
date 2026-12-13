"""ReCam on front-camera fixed-reference edits. The calling controller owns the GPU lock."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
JOB = HERE.parents[1]
sys.path.insert(0, str(JOB / 'recam'))
from common import (CHECKPOINT_SHA, ENV_PYTHON, ROOT, WINDOWS, dependency_identity,
                    ffmpeg_binary, hardware, now, object_sha, read, sha, write)
from prepare_inputs import processed, save_checked, verify_native
from run_route import array, decode_video, pair_path
from run_window import code_identity, rgb_sha, verify_result

WORK = HERE / 'recam'
ROUTE = 'delete_a9_qwen'
CAMERA = 'CAM_FRONT'
REAR = (348, 312, 471, 368)
DEFAULT_CUT = 98  # Last raw from w000_120.


def status(phase, state, **fields):
    event = dict(phase=phase, status=state, pid=os.getpid(), time=now(), **fields)
    write(WORK / 'status.json', event)
    print(state, fields, flush=True)


def record(path):
    return dict(path=str(path), sha256=sha(path))


def originals():
    """Use the published pairs for time, pose, calibration and the smoke-only fallback."""
    pairs, indexes, bases = {}, {}, []
    for start, end in WINDOWS:
        path = pair_path(ROUTE, CAMERA, start, end)
        pair = read(path)
        receipt = ROOT / 'runs' / ROUTE / CAMERA / f'w{start:03}_{end:03}_steps50/complete.json'
        old = read(receipt)['identity']
        assert old['pair_sha256'] == sha(path) and old['prepared_identity'] == pair['prepared_identity']
        assert old['checkpoint_sha256'] == pair['checkpoint_sha256'] == CHECKPOINT_SHA
        assert pair['route'] == ROUTE and pair['camera'] == CAMERA and pair['source_includes_A9'] is False
        assert (old['steps'], old['seed'], old['offset_m']) == (50, 0, 0)
        assert [row['raw'] for row in pair['rows']] == list(range(start, end+1))
        assert (pair['raw_start'], pair['raw_end']) == (start, end)
        for row in pair['rows']:
            assert row['source'] == row['condition'] and row['camera'] == CAMERA
            assert indexes.setdefault(row['raw'], row) == row
        pairs[start] = pair
        bases.append(dict(pair=record(path), receipt=record(receipt), code=old['code'], dependencies=old['dependencies']))
    assert sorted(indexes) == list(range(199))
    return pairs, indexes, bases


def snapshot(phase, originals_by_raw):
    ready = {i for i in range(199) if (HERE / f'selected/{i:03}/provenance.json').is_file()}
    if phase == 'full':
        missing = sorted(set(range(199)) - ready)
        if missing:
            raise ValueError(f'Full run needs all 199 selections. Missing raw {missing}')
        starts = [0, 78]
    else:
        starts = [max((0, 78), key=lambda s: (len(ready.intersection(range(s, s+121))), s))]
    rows = []
    for raw in range(starts[0], starts[-1]+121):
        original = originals_by_raw[raw]
        if raw not in ready:
            assert phase == 'smoke'
            path = Path(original['qwen_composite_path'])
            prov = Path(original['qwen_provenance_path'])
            assert sha(path) == original['qwen_composite_sha256'] and sha(prov) == original['qwen_provenance_sha256']
        else:
            path = HERE / f'selected/{raw:03}/delete_a9.png'
            prov = path.with_name('provenance.json')
        p = read(prov)
        assert p['raw'] == raw and p['checkpoint_sha256'] == CHECKPOINT_SHA, prov
        assert not p.get('old_generated_RGB_reused') and not p.get('raw119_anchor_bypass'), prov
        digest = sha(path)
        if raw in ready:
            assert p['sha256'] == digest, path
            kind, actor = p['kind'], p['actor_sha256']
        else:
            assert p['output_sha256']['delete_a9.png'] == digest, path
            kind, actor = 'smoke_original_fallback', None
        rows.append(dict(raw=raw, selected=raw in ready, image=dict(path=str(path), sha256=digest),
                         kind=kind, actor_sha256=actor, provenance=record(prov)))
    return starts, rows


def prepare(folder, manifest, starts, pairs, originals_by_raw):
    import torch
    torch.set_num_threads(2)
    identity = object_sha(manifest)
    write(folder / 'inputs.json', manifest)
    prepared = {}
    for item in manifest['rows']:
        raw = item['raw']
        row = originals_by_raw[raw].copy()
        image, prov = item['image'], item['provenance']
        with Image.open(image['path']) as src:
            assert src.size == (480, 320) and src.mode == 'RGB', image
            dst = processed(src)
            err = verify_native(src, dst)
        assert sha(image['path']) == image['sha256'] and sha(prov['path']) == prov['sha256']
        data = save_checked(dst, folder / f'prepared/{raw:03}.png')
        same = data['rgb_sha256'] == row['source']['rgb_sha256']
        if not item['selected']:
            assert same
        row.pop('qwen_delivery_row', None)
        row.update(source=data, condition=data, qwen_composite_path=image['path'],
                   qwen_composite_sha256=image['sha256'], qwen_provenance_path=prov['path'],
                   qwen_provenance_sha256=prov['sha256'], native_preprocess_max_tensor_error=err,
                   from_selection=item['selected'], original_input_rgb_equal=same)
        prepared[raw] = row
    paths = {}
    for start in starts:
        path = folder / f'pair_w{start:03}_{start+120:03}.json'
        rows = [prepared[i] for i in range(start, start+121)]
        write(path, dict(pairs[start], rows=rows, prepared_identity=identity))
        paths[start] = path
    return paths, prepared


def inherited_gpu_lock():
    """Keep the controller's existing lock alive even if it exits mid-window."""
    lock = JOB/'queue/gpu.lock'
    if not lock.exists() or not Path('/proc/self/fd').is_dir():
        return ()
    owner = lock.stat()
    for entry in Path('/proc/self/fd').iterdir():
        try:
            if os.path.samestat(entry.stat(), owner):
                return (int(entry.name),)
        except FileNotFoundError:
            continue
    return ()


def window(phase, path, folder, manifest, restore=None):
    steps, mode = (1, 'engineering') if phase == 'smoke' else (50, 'formal')
    pair = read(path)
    argv = [str(ENV_PYTHON), '-Bu', str(ROOT/'run_window.py'), str(path), str(folder),
            '--steps', str(steps), '--phase', mode]
    if restore is not None:
        argv.extend(['--restore', str(restore)])
    status(phase, 'RESTORING' if restore else 'SAMPLING', start=pair['raw_start'],
           steps=steps, progress=str(folder/'progress.json'), receipt=str(folder/'complete.json'))
    cache_hit = (folder/'complete.json').is_file()
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONNOUSERSITE':'1', 'OMP_NUM_THREADS':'4'}
    subprocess.run(argv, check=True, env=env, pass_fds=inherited_gpu_lock())
    proof = verify_result(folder)
    key = proof['identity']
    assert key['pair_sha256'] == sha(path) and key['prepared_identity'] == object_sha(manifest)
    assert key['code'] == manifest['code'] and key['dependencies'] == manifest['dependencies']
    assert key['checkpoint_sha256'] == CHECKPOINT_SHA and (key['camera'], key['route']) == (CAMERA, ROUTE)
    assert (key['seed'], key['offset_m'], proof['phase']) == (0, 0, mode)
    assert key['steps'] == proof['finite_model_outputs'] == len(proof['calls']) == steps
    assert [r['raw'] for r in proof['frames']] == [r['raw'] for r in pair['rows']]
    assert len(set(proof['video']['independent_ffmpeg_decoded_rgb_sha256'])) == 121
    assert proof['cold_restore_from'] == (str(restore) if restore else None)
    if restore:
        assert proof['cold_restore_all_frame_hashes_equal'] is True
    print('REUSED' if cache_hit else 'FINISHED', folder, flush=True)
    summary = dict(**record(folder/'complete.json'), pair=record(path), start=pair['raw_start'],
                   steps=steps, real_cuda_sampling_seconds=proof['real_cuda_sampling_seconds'],
                   wall_seconds=proof['wall_seconds'], peak_reserved_bytes=proof['peak_reserved_bytes'],
                   hardware=proof['hardware'], cold_restore_from=proof['cold_restore_from'])
    return proof['frames'], summary


def smoke(folder, path, manifest):
    first = folder/'first'
    a, first_summary = window('smoke', path, first, manifest)
    b, cold_summary = window('smoke', path, folder/'cold_restore', manifest, first)
    assert [r['rgb_sha256'] for r in a] == [r['rgb_sha256'] for r in b]
    receipts = [first_summary, cold_summary]
    gate = dict(status='PASSED', created=now(), manifest=record(folder/'inputs.json'),
                checkpoint_sha256=CHECKPOINT_SHA, selected_raw=[r['raw'] for r in manifest['rows'] if r['selected']],
                fallback_raw=[r['raw'] for r in manifest['rows'] if not r['selected']],
                window_receipts=receipts, cold_restore_all_frame_hashes_equal=True,
                sampler_midstep_resume=False, frames=121, steps_per_run=1, optimizer_updates=0,
                real_cuda_sampling_seconds=sum(r['real_cuda_sampling_seconds'] for r in receipts))
    frozen = folder/'smoke_complete.json'
    if frozen.exists():
        gate['created'] = read(frozen)['created']
        assert read(frozen) == gate
    else:
        write(frozen, gate)
    write(WORK/'smoke_complete.json', gate)
    status('smoke', 'COMPLETE', receipt=str(WORK/'smoke_complete.json'))


def verify_smoke(manifest):
    path = WORK/'smoke_complete.json'
    gate = read(path)
    assert gate['status'] == 'PASSED' and gate['cold_restore_all_frame_hashes_equal']
    info = read(gate['manifest']['path'])
    assert sha(gate['manifest']['path']) == gate['manifest']['sha256']
    for key in ('code', 'dependencies', 'checkpoint_sha256', 'gpu', 'preprocessing_sha256'):
        assert info[key] == manifest[key], key
    hashes = []
    for item in gate['window_receipts']:
        assert sha(item['path']) == item['sha256'] and sha(item['pair']['path']) == item['pair']['sha256']
        proof = verify_result(Path(item['path']).parent)
        assert proof['identity']['prepared_identity'] == object_sha(info)
        assert proof['identity']['pair_sha256'] == item['pair']['sha256']
        hashes.append([r['rgb_sha256'] for r in proof['frames']])
    assert len(hashes) == 2 and hashes[0] == hashes[1]
    frozen = Path(gate['manifest']['path']).parent/'smoke_complete.json'
    assert read(frozen) == gate
    return record(frozen)


def checked_rgb(row):
    assert sha(row['path']) == row['sha256']
    a = array(row['path'])
    assert a.shape == (480, 832, 3) and rgb_sha(a) == row['rgb_sha256']
    return a


def delta(a, b):
    x0, y0, x1, y1 = REAR
    diff = np.abs(a.astype(np.int16) - b)
    return dict(full=float(diff.mean()), rear=float(diff[y0:y1, x0:x1].mean()))


def profile(series):
    return dict(peak_rear=max(series, key=lambda d: d['rear']),
                peak_full=max(series, key=lambda d: d['full']),
                mean_rear=float(np.mean([d['rear'] for d in series])),
                mean_full=float(np.mean([d['full'] for d in series])))


def diagnose(indexes):
    """Rank counterfactual cuts. The production donor is always fixed at raw098/099."""
    same, transitions = [], []
    prev = None
    for raw in range(78, 121):
        left, right = (checked_rgb(indexes[s][raw]) for s in (0, 78))
        same.append(dict(raw=raw, **delta(left, right)))
        if prev is not None:
            transitions.append(dict(from_raw=raw-1, to_raw=raw, left=delta(prev[0], left),
                                    right=delta(prev[1], right), crossing=delta(prev[0], right)))
        prev = (left, right)
    scale = {k:max(1e-8, float(np.median([r[w][k] for r in transitions for w in ('left','right')])))
             for k in ('rear','full')}
    candidates = []
    for edge in transitions:
        cut = edge['from_raw']
        series = []
        for t in transitions:
            w = 'left' if t['from_raw'] < cut else 'right' if t['from_raw'] > cut else 'crossing'
            series.append(dict(from_raw=t['from_raw'], to_raw=t['to_raw'], **t[w]))
        peaks = profile(series)
        seam = edge['crossing']
        score = sum((seam[k] + peaks['peak_'+k][k])/scale[k] for k in ('rear','full'))
        candidates.append(dict(cut_between_raw=[cut,cut+1], seam=seam, overlap=peaks,
                               raw095_120=profile(series[95-78:]), score=score))
    fixed = candidates[DEFAULT_CUT - 78]
    eligible = [c for c in candidates if all(
        c['seam'][k] <= fixed['seam'][k] and
        c['overlap']['peak_'+k][k] <= fixed['overlap']['peak_'+k][k] and
        c['raw095_120']['peak_'+k][k] <= fixed['raw095_120']['peak_'+k][k]
        for k in ('rear','full'))]
    best = min(eligible, key=lambda c: (c['score'], abs(c['cut_between_raw'][0]-DEFAULT_CUT)))
    return dict(rear_roi_xyxy_832x480=list(REAR), units='mean absolute RGB difference, 0-255',
                overlap_raw=[78,120], same_raw=same, transitions=transitions, fixed=fixed,
                candidate_only=best, candidate_applied=False, candidates=candidates, scale=scale,
                criterion='Minimize sum of seam + overlap peak divided by median in-window MAE per region. '
                          'Reject higher seam, overlap peak or raw095-120 peak in either region.')


def encode(folder):
    target = folder/'result_199_10hz.mp4'
    tmp = folder/'result_199_10hz.partial.mp4'
    subprocess.run([str(ffmpeg_binary()), '-v','error','-nostdin','-y','-framerate','10','-start_number','0',
                    '-i',str(folder/'%03d.png'),'-frames:v','199','-c:v','libx264','-crf','18','-preset','medium',
                    '-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)], check=True)
    video = decode_video(tmp, 199)
    tmp.replace(target)
    video['path'] = str(target)
    return video


def merge(folder, manifest, prepared, frames, receipts, gate):
    indexes = {start:{r['raw']:r for r in rows} for start,rows in frames.items()}
    assert sorted(indexes) == [0,78]
    for start, rows in indexes.items():
        assert sorted(rows) == list(range(start, start+121))
    out = folder/'merged'
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        done = read(out/'complete.json')
        assert done['prepared_identity'] == object_sha(manifest)
        assert done['window_receipts'] == receipts and len(done['rows']) == 199
        assert done['cut_between_raw'] == [DEFAULT_CUT, DEFAULT_CUT+1]
        for key in ('overlap_metrics', 'video', 'manifest', 'smoke_receipt'):
            assert sha(done[key]['path']) == done[key]['sha256']
        for raw, row in enumerate(done['rows']):
            start = 0 if raw <= DEFAULT_CUT else 78
            assert row['raw'] == raw and row['donor_start'] == start
            assert row['path'] == str(out/f'{raw:03}.png')
            assert row['sha256'] == indexes[start][raw]['sha256']
            assert row['rgb_sha256'] == indexes[start][raw]['rgb_sha256']
            checked_rgb(row)
        return out
    audit = diagnose(indexes)
    rows, transitions, previous = [], [], None
    for raw in range(199):
        start = 0 if raw <= DEFAULT_CUT else 78
        source = indexes[start][raw]
        target = out/f'{raw:03}.png'
        if not target.exists():
            tmp = target.with_suffix('.partial.png')
            shutil.copyfile(source['path'], tmp)
            tmp.replace(target)
        inp = prepared[raw]
        assert inp['from_selection'] and inp['source'] == inp['condition']
        assert sha(inp['qwen_composite_path']) == inp['qwen_composite_sha256']
        assert sha(inp['qwen_provenance_path']) == inp['qwen_provenance_sha256']
        assert sha(inp['source']['path']) == inp['source']['sha256']
        row = dict(raw=raw, path=str(target), sha256=source['sha256'], rgb_sha256=source['rgb_sha256'],
                   donor_start=start, donor_index=raw-start, donor_path=source['path'], width=832, height=480,
                   input_rgb_sha256=inp['source']['rgb_sha256'], composite_sha256=inp['qwen_composite_sha256'],
                   provenance_sha256=inp['qwen_provenance_sha256'], kind=manifest['rows'][raw]['kind'])
        assert row['rgb_sha256'] != row['input_rgb_sha256']
        current = checked_rgb(row)
        if previous is not None:
            transitions.append(dict(from_raw=raw-1, to_raw=raw, **delta(previous,current)))
        previous = current
        rows.append(row)
    assert len({r['rgb_sha256'] for r in rows}) == 199
    assert {k:transitions[DEFAULT_CUT][k] for k in ('rear','full')} == audit['fixed']['seam']
    assert profile(transitions[95:120]) == audit['fixed']['raw095_120']
    audit.update(merged_transitions=transitions, raw000_198=profile(transitions))
    write(out/'overlap_metrics.json', audit)
    video = encode(out)
    result = dict(status='RECAM_199_COMPLETE', created=now(), route=ROUTE, camera=CAMERA,
                  checkpoint_sha256=CHECKPOINT_SHA, fps=10, physical_offset_m=0, steps=50, seed=0,
                  rows=rows, video=video, window_receipts=receipts, smoke_receipt=gate,
                  manifest=record(folder/'inputs.json'), prepared_identity=object_sha(manifest),
                  native_window_frames=242, merged_frames=199, overlap_frames=43, optimizer_updates=0,
                  real_cuda_sampling_seconds=sum(r['real_cuda_sampling_seconds'] for r in receipts),
                  changed_input_raw=[i for i in range(199) if not prepared[i]['original_input_rgb_equal']],
                  cut_between_raw=[DEFAULT_CUT, DEFAULT_CUT+1], seam=audit['fixed']['seam'],
                  raw095_120=audit['fixed']['raw095_120'], overlap_metrics=record(out/'overlap_metrics.json'),
                  candidate_only=audit['candidate_only'], candidate_applied=False,
                  all_frames_true_native_model_output=True, human_verdict=None)
    write(out/'complete.json', result)
    return out


def publish(out):
    """Publish an entire verified directory at once. Older versions remain immutable."""
    link = HERE/'merged'
    if link.is_dir() and not link.is_symlink():
        link.rmdir()  # Only accept an empty placeholder.
    tmp = HERE/f'.merged.{os.getpid()}'
    tmp.symlink_to(out.relative_to(HERE), target_is_directory=True)
    tmp.replace(link)
    assert (link/'complete.json').samefile(out/'complete.json')
    assert all((link/f'{i:03}.png').samefile(out/f'{i:03}.png') for i in range(199))
    status('full', 'COMPLETE', receipt=str(link/'complete.json'), sha256=sha(link/'complete.json'))


def run(phase):
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    status(phase, 'VERIFYING_INPUTS')
    pairs, originals_by_raw, bases = originals()
    starts, rows = snapshot(phase, originals_by_raw)
    observed = hardware()
    deps, code = dependency_identity(), code_identity()
    assert all(b['dependencies'] == deps and b['code'] == code for b in bases)
    manifest = dict(phase=phase, checkpoint_sha256=CHECKPOINT_SHA, base=bases, rows=rows, code=code,
                    dependencies=deps, gpu=observed['gpu'], driver_sha256=sha(Path(__file__)),
                    preprocessing_sha256=sha(ROOT/'prepare_inputs.py'))
    gate = verify_smoke(manifest) if phase == 'full' else None
    folder = WORK / phase / object_sha(manifest)
    status(phase, 'PREPARING', folder=str(folder), selected=sum(r['selected'] for r in rows))
    paths, prepared = prepare(folder, manifest, starts, pairs, originals_by_raw)
    if phase == 'smoke':
        smoke(folder, paths[starts[0]], manifest)
        return
    frames, receipts = {}, []
    for start in starts:
        frames[start], receipt = window(phase, paths[start], folder/f'w{start:03}_{start+120:03}_steps50', manifest)
        receipts.append(receipt)
    status(phase, 'MERGING', receipts=[r['path'] for r in receipts])
    publish(merge(folder, manifest, prepared, frames, receipts, gate))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('smoke','full'), required=True)
    args = parser.parse_args()
    try:
        run(args.phase)
    except Exception:
        status(args.phase, 'FAILED', trace=traceback.format_exc())
        raise
