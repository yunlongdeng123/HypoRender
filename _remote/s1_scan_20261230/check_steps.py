"""Read-only CPU audit of a completed prefix of the all-view B6 run.

check(root, through=None, *, kind=None, verify_sha=False) returns JSON-safe data.
root is a pilot or fit directory. No torch import, GPU access, cache or file writes.
By default consume native sidecars, the verified child receipts and file sizes.
--verify-sha additionally streams every permanent checkpoint and restore probe.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
JOB = Path('/root/autodl-tmp/_wsjob') / HERE.name
CAMS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
PILOT = {'test_R': (None, 0, 2000), 'replay': ('test_R', 600, 611),
         'test_SH': ('test_R', 2000, 2001)}
FIT = {'R': (None, 0, 2000)}
for prev, a, b in zip(('R', '5000', '10000', '15000', '20000'),
                      (2000, 5000, 10000, 15000, 20000),
                      (5000, 10000, 15000, 20000, 25000)):
    FIT[str(b)] = (prev, a, b)


def require(test, why):
    if not test:
        raise ValueError(why)


def finite(value):
    val = float(value)
    require(math.isfinite(val), 'nonfinite JSON number')
    return val


def read(path):
    return json.loads(path.read_bytes(), parse_float=finite, parse_constant=finite)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest_ok(s):
    return isinstance(s, str) and len(s) == 64 and set(s) <= set('0123456789abcdef')


def schedule(stop):
    """Rebuild image IDs, camera timestamps and independent RandomState shifts."""
    import numpy as np
    d = JOB / 'runtime'
    bound = read(JOB / 'bound.json')
    cfg = read(d / 'config_C.json')
    views = Path(cfg['front3_views'])
    for path in (views, d / 'config_C.json', d / 'engine/utils/hybrid30k_runtime.py'):
        require(sha(path) == bound['files'][str(path)], f'unbound input {path}')
    require(cfg['seed'] == bound['seed'] == 0 and not cfg['eval']
            and cfg['frame_interval'] == .02 and cfg['lambda_self_supervision'] == .5,
            'unexpected sampler config')
    time = read(d / 'inputs/explicit_timeline.json')
    require(not time['holdout_raws'] and len(time['frames']) == 199, 'timeline')
    images = {}
    for i, f in enumerate(time['frames']):
        require(f['raw'] == i and f['id'] == f'0065{i:03d}' and
                f['model_time'] == cfg['followup_scene_spec']['model_timestamps'][i],
                f'front camera {i}')
        images['image_0/' + f['id']] = (i, CAMS[0], f['model_time'])
    rows = read(views)
    require(len(rows) == 597 and all(v['train'] for v in rows), 'view split')
    for v in rows:
        i, name = v['raw'], v['camera']
        if name != CAMS[0]:
            key = f"{Path(v['image']).parent.name}/{i:03d}_{name}"
            images[key] = (i, name, v['model_timestamp'])
    ids = sorted(images)
    require(len(ids) == 597 and {(a, c) for a, c, _ in images.values()} ==
            {(a, c) for a in range(199) for c in CAMS}, 'camera roster')
    rng = random.Random(cfg['seed'])
    shifts = np.random.RandomState(cfg['seed'])
    out, stack = [None], []
    for _ in range(stop):
        if not stack:
            stack = ids.copy()
        frame = images[stack.pop(rng.randrange(len(stack)))]
        dt = (3 * (shifts.random_sample() - .5) * cfg['frame_interval']
              if shifts.random_sample() < cfg['lambda_self_supervision'] else None)
        out.append((*frame, dt))
    return out


def checkpoint(path, step, method, must_exist, verify_sha):
    meta = read(Path(str(path) + '.json'))
    require(meta['status'] == 'COMPLETE_STATE_SAVED' and meta['step'] == step and
            meta['method'] == method and digest_ok(meta['sha256']) and meta['bytes'] > 0,
            f'bad native checkpoint receipt {path}')
    if path.exists() or must_exist or verify_sha:
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == meta['bytes'],
                f'checkpoint missing or size mismatch {path}')
        if verify_sha:
            require(sha(path) == meta['sha256'], f'checkpoint SHA mismatch {path}')
    return meta


def stage_info(folder, parent, start, stop, pilot, latest, verify_sha):
    method = 'R' if stop <= 2000 else 'SH'
    shared = start == 2000
    objective = 'legacy' if method == 'R' else 'domain'
    bound = read(folder / 'bound.json')
    require(bound['pins'] == sha(JOB / 'bound.json') and
            (bound['first'], bound['stop'], bound['shared']) == (start, stop, shared),
            f'{folder}: stage binding')
    protocol = read(folder / 'effective_protocol.json')
    phase = protocol['phase']
    require((phase in ('smoke', 'replay')) if pilot else phase == 'formal', f'{folder}: phase')
    require((protocol['start_step'], protocol['stop_step'], protocol['method'],
             protocol['shadow_geometry'], protocol['shadow_objective'], protocol['phase'])
            == (start, stop, method, 'R', objective, phase), f'{folder}: training contract')
    loaded = read(folder / 'loaded_protocol.json')
    require(loaded['train_raws'] == list(range(199)) and loaded['train_views'] == 597
            and loaded['validation_views'] == 0 and not loaded['validation_raws']
            and tuple(loaded['camera_names']) == CAMS, f'{folder}: camera setup')
    confidence = read(folder / 'confidence_receipt.json')
    require(confidence['status'] == 'PASS_TRAINING_ONLY_CONFIDENCE' and
            confidence['frames'] == list(range(199)) and confidence['observations'] == 597
            and confidence['heldout_frames_used'] == 0 and digest_ok(confidence['map_sha256']),
            f'{folder}: observation confidence')
    rgb = read(folder / 'rgb_input.json')
    rgb_ref = read(JOB / 'rgb/verified.json')
    require(all(rgb[k] == rgb_ref[k] for k in ('training_views', 'training_times', 'source_sha256',
             'manifest_sha256', 'original_manifest_sha256')), f'{folder}: RGB input')
    argv = bound['argv']
    require('--checkpoint-only' in argv and '--min-seconds' not in argv and
            ('--shared' in argv) == shared and ('--resume' in argv) == bool(parent) and
            argv[argv.index('--phase') + 1] == phase and argv[argv.index('--method') + 1] == method and
            int(argv[argv.index('--until') + 1]) == stop,
            f'{folder}: launcher arguments')
    final = read(folder / 'finished.json')
    last = read(folder / 'last_checkpoint.json')
    target = folder / f'complete_{stop:06d}.pt'
    meta = checkpoint(target, stop, method, latest, verify_sha)
    require(final['status'] == 'TRAIN_CHECKPOINT_COMPLETE' and final['method'] == method and
            final['phase'] == phase and final['step'] == final['counters']['optimizer_updates'] ==
            last['step'] == stop and final['counters']['smoke'] is pilot and
            final['checkpoint'] == last['path'] == str(target) and last['sha256'] == meta['sha256']
            and final['origin'] == protocol['origin'] == meta['origin'], f'{folder}: completion')
    if pilot:
        for k in (600, 611, 1200):
            if start < k < stop:
                checkpoint(folder / f'complete_{k:06d}.pt', k, method, False, verify_sha)
    mode = 'initial'
    if parent:
        source = folder.parent / parent / f'complete_{start:06d}.pt'
        require(argv[argv.index('--resume') + 1] == str(source), f'{folder}: wrong parent')
        pred = checkpoint(source, start, 'R' if start <= 2000 else 'SH', False, False)
        probe = checkpoint(folder / 'restore_probe_complete.pt', start, method, False, verify_sha)
        restoration = read(folder / 'restore.json')
        excepted = {'method', 'origin', 'shadow_contract'} if shared else set()
        if shared and pilot:
            excepted.update(('receiver_cache', 'road_cache'))
        require(restoration['exact'] is (not shared) and set(restoration['exclusions']) == excepted
                and min(restoration['tensors'], restoration['arrays']) > 0
                and restoration['parent'] == pred['sha256'] and restoration['probe'] == probe['sha256']
                and probe['origin'] == meta['origin'], f'{folder}: restore receipt')
        if shared:
            require(meta['origin']['source'] == str(source) and
                    meta['origin']['sha256'] == pred['sha256'] and
                    meta['origin']['shared_updates'] == 2000, f'{folder}: R to SH')
        else:
            require(meta['origin'] == pred['origin'], f'{folder}: inherited state')
        mode = 'shared_R_to_SH' if shared else 'exact'
    return final, meta['sha256'], mode

def scan(folder, start, stop, pilot, draws, final, reference, digest):
    cuda = wall = 0.
    loss_min, loss_max, peak, previous_wall = math.inf, -math.inf, 0., 0.
    counts = dict.fromkeys(CAMS, 0)
    unique = set()
    next_step = start + 1
    errors = []
    replay = folder.name == 'replay'
    with (folder / 'steps.jsonl').open('rb') as log:
        for line in log:
            where = f'{folder.name} step {next_step}'
            require(line.endswith(b'\n') and next_step <= stop, f'{where}: extra or partial row')
            row = json.loads(line, parse_float=finite, parse_constant=finite)
            i = row['step']
            require(i == next_step, f'{where}: got step {i}')
            next_step += 1
            raw, name, timestamp, shift = draws[i]
            sample = (row['raw'], row['camera_name'], row['pose_timestamp'], row['time_shift'])
            require(sample == draws[i] and row['observation_id'] == f'{raw:03d}/{name}',
                    f'{where}: sampler {sample} vs request {draws[i]}')
            counts[name] += 1
            unique.add((raw, name))
            if not replay:
                digest.update(f'{i},{raw},{name},{shift}\n'.encode())
            s = row['stats']
            mode = 'R' if i <= 2000 else 'SH'
            w, h = (480, 320) if i < 500 else (960, 640)
            require((s['grid_arm'], s['rgb_phase'], s['rgb_width'], s['rgb_height'],
                     s['rgb_first_960'], s['geometry_width'], s['geometry_height']) ==
                    ('B6', mode, w, h, 500, 480, 320), f'{where}: resolution or phase')
            require(s['rgb_target'] == ('legacy_front' if name == CAMS[0] else 'rectified_side'),
                    f'{where}: target')
            require(row['shadow_active'] is (mode == 'SH' and (pilot or i >= 4000))
                    and row['shadow_objective'] == ('legacy' if mode == 'R' else 'domain')
                    and row['active_transfer_slots'] == 0, f'{where}: shadow schedule')
            loss = row['loss']
            require(type(loss) in (float, int) and math.isfinite(loss), f'{where}: loss')
            loss_min = min(loss_min, loss)
            loss_max = max(loss_max, loss)
            peak = max(peak, row['memory_peak_mib'])
            dt = row['iteration_cuda_event_seconds']
            dw = row['iteration_wall_seconds']
            cuda += dt
            wall += dw
            require(min(dt, dw) > 0 and row['wall_seconds'] >= previous_wall and
                    math.isclose(row['training_cuda_event_seconds'], cuda, rel_tol=1e-10)
                    and math.isclose(row['training_iteration_wall_seconds'], wall, rel_tol=1e-10),
                    f'{where}: training time')
            previous_wall = row['wall_seconds']
            if pilot and 601 <= i <= 611:
                if replay:
                    sample0, loss0 = reference[i]
                    err = abs(loss - loss0)
                    require(sample == sample0 and err < 1e-4, f'{where}: replay abs error {err}')
                    errors.append(err)
                else:
                    reference[i] = (sample, loss)
    require(next_step == stop + 1 and
            math.isclose(cuda, final['training_cuda_event_seconds'], rel_tol=1e-10) and
            math.isclose(wall, final['training_iteration_wall_seconds'], rel_tol=1e-10),
            f'{folder}: missing steps or clock mismatch')
    result = dict(start=start, stop=stop, updates=stop - start, cuda_seconds=cuda,
                  iteration_wall_seconds=wall, peak_mib=peak, observed_views=len(unique),
                  samples=counts, loss_min=loss_min, loss_max=loss_max)
    if replay:
        require(len(errors) == 11, 'missing replay comparisons')
        result.update(max_abs_loss_error=max(errors), identical_draws=len(errors))
    return result


def check(root, through=None, *, kind=None, verify_sha=False):
    """Verify a continuous completed prefix. An explicit through requires its completion."""
    path = Path(root)
    root = (path if path.is_absolute() else JOB / path).resolve()
    if through is not None:
        through = str(through)
    if kind is None:
        if through is not None:
            kind = 'pilot' if through in PILOT else 'fit'
        else:
            require((root / 'test_R').is_dir() != (root / 'R').is_dir(),
                    'specify kind="pilot" or kind="fit"')
            kind = 'pilot' if (root / 'test_R').is_dir() else 'fit'
    require(kind in ('pilot', 'fit'), 'unknown run kind')
    pilot = kind == 'pilot'
    plan = PILOT if pilot else FIT
    if through is None:
        done = [k for k in plan if (root / k / 'finished.json').is_file()]
        require(done, f'{root}: no completed stage')
        through = done[-1]
    require(through in plan, f'unknown stage {through}')
    names = list(plan)[:list(plan).index(through) + 1]
    top = max(plan[k][2] for k in names)
    draws = schedule(top)
    digest = hashlib.sha256()
    reference, stages = {}, {}
    for name in names:
        parent, start, stop = plan[name]
        folder = root / name
        final, sha256, restore = stage_info(folder, parent, start, stop, pilot,
                                           name == through, verify_sha)
        detail = scan(folder, start, stop, pilot, draws, final, reference, digest)
        detail.update(checkpoint_sha256=sha256, restore=restore)
        stages[name] = detail
    primary = [stages[n] for n in names if n != 'replay']
    cuda = sum(s['cuda_seconds'] for s in primary)
    wall = sum(s['iteration_wall_seconds'] for s in primary)
    unique = len({s[:2] for s in draws[1:]})
    require(unique == 597 and sum(s['updates'] for s in primary) == top,
            'incomplete schedule')
    complete = len(names) == len(plan)
    if pilot and complete:
        require(cuda >= 600, f'smoke CUDA seconds {cuda:.6f} below 600 (excluding replay)')
    result = dict(status='PASS', root=str(root), kind=kind, through=through, complete=complete,
                  updates=top, views=unique, cycles=top // 597, partial_cycle=top % 597,
                  rgb_480=min(top, 499), rgb_960=max(0, top - 499),
                  former_holdout_draws=sum(s[0] % 5 == 4 for s in draws[1:]),
                  sample_sha256=digest.hexdigest(), cuda_seconds=cuda,
                  iteration_wall_seconds=wall, replay_cuda_seconds=stages.get('replay', {}).get('cuda_seconds', 0.),
                  replay_updates=stages.get('replay', {}).get('updates', 0),
                  checkpoint_check='sha256' if verify_sha else 'native_receipts_and_sizes',
                  stages=stages)
    return result


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    os.nice(19 - os.nice(0))
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    sys.dont_write_bytecode = True
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root')
    p.add_argument('through', nargs='?')
    p.add_argument('--kind', choices=('pilot', 'fit'))
    p.add_argument('--verify-sha', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.root, args.through, kind=args.kind, verify_sha=args.verify_sha),
                     allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
