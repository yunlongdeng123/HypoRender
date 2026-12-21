"""CPU follow-up for the frozen scene-065 evaluation. Run in hyporender-cpu.

  python -Bu finish_routes.py --tag baseline_audit
  python -Bu finish_routes.py --tag routes_v1 recon_recam qwen qwen_recam

No extra routes reads the original paired observations only. With extras, rerun
the same command after interruption. Separate tags keep input versions apart.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONNOUSERSITE='1')
sys.dont_write_bytecode = True

import cv2
import numpy as np
from geometry import A, D, SETS, check, read, require, save, sha
from evaluate import BASE, EXTRA, PINS, catalog
from summarize import interval, ratio

BASELINE = D/'paired'
GEN = D/'generation'
PIN = '52645c50bcdb176932a71fb7f1e89c9b470bf844cb2e8c727574f7d2946e3d6e'
FIELDS = ('raw', 'pair', 'group', 'n')


def digest(path):
    return sha(check(path))


def obj_sha(x):
    return sha(json.dumps(x, sort_keys=True, allow_nan=False, separators=(',', ':')).encode())


def baseline():
    receipt = read(BASELINE/'light/receipt.json', PIN)
    proofs = receipt['hashes']
    paths = [A/(s+'.py') for s in ('evaluate','geometry','alignment','verify','control','summarize')]
    paths += [D/'motion/index.json', BASELINE/'all/results.json', BASELINE/'tests.json',
              BASELINE/'control.json', BASELINE/'light/summary.json']
    for p in paths:
        check(p, proofs[str(p)])
    return read(BASELINE/'light/summary.json')


def manifest(route):
    """Follow only finished publications and reconcile every selected frame with its source."""
    base = GEN/route
    if route == 'qwen':
        path = base/'manifest.json'
        doc = read(path)
        provenance = doc['provenance']
        engine = provenance['engineering']
        gate = read(engine['smoke'], engine['sha256'])
        version = obj_sha(provenance['version'])
        inputs = read(GEN/'qwen_full/inputs_597.json', provenance['version']['source'])
        require(digest(Path(provenance['version_root'])/'manifest.json') == digest(path)
                and doc['recipe'] == inputs['recipe'] and provenance['formal']['images'] == 597
                and gate['version'] == provenance['version'] and gate['cuda_s'] >= 600
                and gate['cold_rgb_and_rgba_equal'], 'Qwen formal output or smoke')
        for i, (r, src) in enumerate(zip(doc['rows'], inputs['rows'], strict=True)):
            require(r['identity'] == dict(phase='formal', version=version, index=i)
                    and r['steps'] == 8 and all(r[k] == src[k] for k in
                    ('camera', 'raw', 'source_condition_sha256')), 'Qwen frame identity')
    else:
        latest = read(base/'latest.json')
        path = Path(latest['path'])
        doc = read(path, latest['sha256'])
        root = Path(doc['root'])
        gate = read(root/'smoke.json', doc['smoke_sha256'])
        plan = read(base/'plan.json', doc['plan_sha256'])
        qpin = digest(GEN/'qwen/manifest.json') if route == 'qwen_recam' else None
        require(path == root/'manifest.json' and root.parent == base
                and gate['route'] == plan['route'] == route and plan['qwen_manifest_sha256'] == qpin
                and gate['engineering_cuda_s'] >= 600 and gate['cold_replay_identical_frames'] == 121
                and gate['next_window_entry'] and doc['formal_steps'] == 300 and doc['steps'] == 50
                and doc['cut_raw'] == 99 and doc['seed'] == doc['physical_offset_m'] == 0,
                'ReCam smoke, method or inputs')
        windows = {}
        for job, pin in zip(plan['pairs'], doc['windows'], strict=True):
            cam, start = job['camera'], job['start']
            w = read(root/'formal'/cam/f'{start:03d}'/'complete.json')
            b = w['binding']
            require(obj_sha(w) == pin and len(w['frames']) == 121 and b['phase'] == 'formal'
                    and b['camera'] == cam and b['start'] == start and b['route'] == route
                    and b['pair_sha256'] == job['sha256'] and b['steps'] == len(w['calls']) == 50,
                    'ReCam window receipt')
            windows[cam,start] = w['frames']
        require(len(windows) == 6, 'six donor windows')
        for r in doc['rows']:
            start = 0 if r['raw'] < 99 else 78
            f = windows[r['camera'],start][r['raw']-start]
            require(r['donor_window'] == [start, start+120] and f['raw'] == r['raw']
                    and all(f[k] == r['frame_'+k] for k in ('path', 'sha256', 'rgb_sha256'))
                    and f['source_condition_sha256'] == r['source_condition_sha256'], 'donor frame')
    require(doc['route'] == route and doc['canvas_wh'] == [832,480] and len(doc['rows']) == 597
            and len({x['frame_rgb_sha256'] for x in doc['rows']}) == 597
            and doc['source_manifest_sha256'] == PINS['keep'], 'incomplete or mixed route')
    return path


def stage(root, name, command, files, lock):
    """Completed stages are immutable. Partial stages restart from their first frame."""
    stamp = root/(name+'.done.json')
    def record():
        return dict(command=command, files={str(f.relative_to(root)):digest(f) for f in files})
    if stamp.exists():
        require(read(stamp) == record(), 'changed output in '+name)
        print('REUSED', name, flush=True)
        return
    log = root/f'{name}.{time.time_ns()}.log'
    print('RUN', name, log, flush=True)
    with log.open('xb') as handle:
        subprocess.run([sys.executable, '-Bu', *command], cwd=A, check=True, stdout=handle,
                       stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
    save(stamp, record())


def pipeline(root, paths, lock):
    extras = [arg for p in paths for arg in ('--extra', str(p))]
    for split in ('four','clip','all'):
        group = root/split
        files = [group/'results.json', *(group/f'{i:03d}.npz' for i in SETS[split])]
        stage(root, split, ['evaluate.py',split,'--tag',root.name,*extras], files, lock)
    stage(root,'verify',['verify.py','--replay','--tag',root.name],[root/'tests.json'],lock)
    stage(root,'control',['control.py',root.name],[root/'control.json'],lock)
    stage(root,'summarize',['summarize.py',root.name],
          [root/'light'/n for n in ('summary.json','observations.csv','samples.json')],lock)


def joined(root, routes, pins):
    """Recheck physical beam selection and first three columns against the CPU run.

    LK common masks change if a route is added. Do not require those conditional
    medians to equal the three-route result.
    """
    full = read(root/'all/results.json')
    ctrl = read(root/'control.json')
    test = read(root/'tests.json')
    summary = read(root/'light/summary.json')
    require(full['routes'] == summary['routes'] == routes and full['extra'] == pins
            and full['raws'] == SETS['all'] and full['input_sha256'] == PINS
            and full['geometry'] == digest(D/'motion/index.json')
            and full['evaluator'] == digest(A/'evaluate.py') and full['alignment'] == digest(A/'alignment.py')
            and ctrl['script'] == digest(A/'control.py'), 'result identity')
    require(summary['result_sha256'] == test['results_sha256'] == ctrl['result_sha']
            == digest(root/'all/results.json') and test['primary_rows_and_matches_exact']
            and test['repeated_raws'] == 17 and summary['controls_sha256'] == digest(root/'control.json')
            and summary['rows_sha256'] == digest(root/'light/observations.csv'), 'test linkage')
    orig = read(BASELINE/'all/results.json')
    ctrl0 = read(BASELINE/'control.json')
    rows = []
    for r, c, old, ref in zip(full['rows'], ctrl['rows'], orig['rows'], ctrl0['rows'], strict=True):
        require(all(r[k] == c[k] == old[k] == ref[k] for k in FIELDS)
                and r['beams'] == old['beams'] and c['core_n'] == ref['core_n'], 'changed support')
        for a,b,key in ((r,old,'mae'), (r,old,'matches'), (r,old,'mae_uncompensated'),
                        (c,ref,'real_delta_error'), (c,ref,'exact_mae')):
            require(len(a[key]) == len(routes) and np.isfinite(a[key]).all()
                    and np.allclose(a[key][:3], b[key], atol=1.e-9, rtol=0), 'baseline '+key)
        prev = old['shift'] or {}
        cur = r['shift'] or {}
        estimates = cur.get('estimates', [])
        require(cur.get('samples') == prev.get('samples') and estimates[:3] == prev.get('estimates', [])
                and len(estimates) == (len(routes) if 'estimates' in prev else 0), 'shift replay')
        rows.append({**r,**c})
    return rows, summary


def comparison(rows, values, names):
    """One vote per raw, pair and vehicle (or static region)."""
    if not rows:
        return None
    data = np.asarray(values, dtype='d')
    require(data.shape == (len(rows),len(names)) and np.isfinite(data).all(), 'unusable estimates')
    mean = data.mean(0)
    delta = data[:,-1]-data[:,-2]
    return dict(mean=dict(zip(names,mean.tolist())), change_vs_native=float(delta.mean()),
                change_pct=ratio(mean[-2],mean[-1]), lower=int((delta<0).sum()),
                block_delta_95=interval(rows,delta))


def section(data, routes, j, vehicle):
    """Select real, native and exactly one comparison route. Other routes never gate a pair."""
    rows = [r for r in data if r['n'] >= 30]
    ids = [0,1,j]
    names = [routes[i] for i in ids]
    result = dict(units=len(rows), frames=len({r['raw'] for r in rows}), points=sum(r['n'] for r in rows))
    for key in ('mae', 'real_delta_error'):
        result[key] = comparison(rows, [[r[key][i] for i in ids] for r in rows], names)
    if not vehicle:
        return result
    eligible = [r for r in rows if 'estimates' in r['shift']]
    def estimate(r,i):
        return r['shift']['estimates'][i]
    valid = {routes[i]:sum(estimate(r,i)['ok'] for r in eligible) for i in ids}
    position = dict(eligible=len(eligible), valid=valid)
    for label, indices in [('with_native',[1,j]), ('with_real_native',ids)]:
        ok = [r for r in eligible if all(estimate(r,i)['ok'] for i in indices)]
        # Explicit pairwise position means. The real branch is absent in the two-way table.
        metrics = comparison(ok, [[estimate(r,i)['px'] for i in indices] for r in ok],
                             [routes[i] for i in indices])
        position[label] = dict(common=len(ok), frames=len({r['raw'] for r in ok}), px=metrics)
    result['position'] = position
    return result


def report(rows, routes, ref):
    targets = {}
    for j in range(2,len(routes)):
        groups = {}
        for title, data, vehicle in (
            ('vehicle_all',[r for r in rows if r['group']!='static'],True),
            ('static_all',[r for r in rows if r['group']=='static'],False),
            ('without_a19',[r for r in rows if r['group'] not in ('static','a19')],True)):
            block = section(data,routes,j,vehicle)
            groups[title] = block
            if j != 2:
                continue
            expected = ref['groups'][title]
            for k in ('units','frames','points'):
                require(block[k]==expected['main'][k], 'summary '+k)
            for k in ('mae','real_delta_error'):
                require(np.allclose(list(block[k]['mean'].values()),expected['main'][k],
                                    atol=1.e-9,rtol=0), 'summary '+k)
            if vehicle:
                p = block['position']
                t = p['with_real_native']
                old = expected['position']
                require(p['eligible']==old['eligible'] and list(p['valid'].values())==old['matched']
                        and t['common']==old['common'] and np.allclose(list(t['px']['mean'].values()),
                        old['mean_px'],atol=1.e-9,rtol=0), 'summary position')
        targets[routes[j]] = groups
    return dict(scene='waymo-val-065',routes=routes,units='equal weight per raw, camera pair and group',
                min_points=30,mae='RGB MAE at fixed common beams, 8-bit',
                real_delta_error='MAE of signed front-minus-side RGB residual relative to real',
                position='bidirectional local image displacement at 832x480, confident estimates only',
                block_delta_95='blocks of 10 raw frames, 5000 draws, seed 65021, descriptive only',
                baseline_rows_verified=len(rows),comparisons=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',required=True)
    parser.add_argument('routes',nargs='*',metavar='ROUTE',help=', '.join(EXTRA))
    args = parser.parse_args()
    require(args.tag.isidentifier() and args.tag not in ('base','paired','motion','generation','evidence',
            'report','review','calibrated','geometry'), 'choose a fresh evaluation tag')
    require(len(args.routes)==len(set(args.routes)) and set(args.routes)<=set(EXTRA), 'unknown or duplicate route')
    ref = baseline()
    paths = [manifest(r) for r in args.routes]
    pins = {str(p):digest(p) for p in paths}
    if paths:
        for g in read(D/'motion/index.json')['rows']:
            check(D/'motion'/('%03d.npz'%g['raw']), g['sha256'])
        _, extra = catalog(paths)
        require(list(extra)==args.routes, 'manifest order')
        for table in extra.values():
            for r in table.values():
                check(r['frame_path'], r['frame_sha256'])
    routes = BASE+args.routes
    root = D/args.tag
    require(not root.is_symlink() and root.parent==D, 'unsafe output path')
    record = dict(tag=args.tag, routes=routes, extra=pins, baseline_receipt=PIN,
                  script=digest(__file__), python=sys.executable, numpy=np.__version__, opencv=cv2.__version__,
                  source=str(root if paths else BASELINE))
    binding = root/'binding.json'
    if not root.exists():
        root.mkdir()
        save(binding,record)
    with binding.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(read(binding)==record, 'input, code or environment changed: use a new tag')
        if paths:
            pipeline(root, paths, lock)
        origin = root if paths else BASELINE
        rows, summary = joined(origin,routes,pins)
        require(pins == {str(p):digest(p) for p in paths} and digest(__file__)==record['script'],
                'changed input during evaluation')
        compact = report(rows,routes,ref)
        compact.update(result_sha256=summary['result_sha256'],summary_sha256=digest(origin/'light/summary.json'),
                       controls_sha256=summary['controls_sha256'],geometry_sha256=summary['geometry_sha256'],
                       manifests=pins,baseline_summary_sha256=digest(BASELINE/'light/summary.json'))
        output = root/'light/paired_routes.json'
        if output.exists():
            require(read(output)==compact,'paired report changed')
        else:
            save(output,compact)
        receipt = dict(binding=record, paired_routes_sha256=digest(output),
                       stages={p.name:digest(p) for p in sorted(root.glob('*.done.json'))},
                       baseline_verified=True, output=str(output), gpu_calls=0)
        end = root/'light/finish.json'
        if end.exists():
            require(read(end)==receipt,'changed finish receipt')
        else:
            save(end,receipt)
        print('PASS',output,digest(output),flush=True)


if __name__ == '__main__':
    main()

