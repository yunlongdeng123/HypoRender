"""Eight independent a17 range probes. Default is CPU-only. Run via range_qwen.sh.

Only the longitudinal position of a17 changes at the selected tick. Every source
comes from the exact saved 35K sensor, never the original cut-in RGB or its masks.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile
import numpy as np

D = Path(__file__).resolve().parent
T, J = D.parent, D.parent.parent
A, G = T / 'diag', D / 'range_diff'
C = J / 'cutgate'
sys.path[:0] = [str(C), str(A), str(T), str(J)]
import plan
from plan import sha, read, save, need, stem

RAWS = [60, 70, 75, 85]
NAMES = ['gap06', 'gap12']
SIDES = ('front_left', 'front_right')
READY = 'a3c393af84216ae082430ad3d33e0d837af8900825850b20963eeaf85fd3a18a'
SOURCE = D / 'range_source.json'
CAPTURED = D / 'range_captured.json'
ADMITTED = D / 'range_admitted.json'


def base(name, i):
    need(name in NAMES and i in RAWS, 'range case')
    return A / 'range_renders' / stem(i) / name


def mask(name, i):
    return G / name / 'masks' / stem(i) / 'front.npz'


def validate(i, k, data, view):
    # Raw range renders have a single RGB digest. The old cleaner also had a
    # native_rgb field, pointing to exactly this pre-clean version.
    need(k == 'front' and 'native_rgb_sha256' not in view, 'expected uncleaned 35K')
    plan.validate(i, k, data, dict(view, native_rgb_sha256=view['rgb_sha256']))
    m = data['owner'] == 18
    depth = data['depth']
    need(m.shape == depth.shape == (320, 480) and np.isfinite(depth[m]).all()
         and (depth[m] > 0).all(), 'invalid visible depth')


class SensorRoots:
    def __init__(self, name):
        self.name = name

    def __truediv__(self, key):
        need(key in [stem(i) for i in RAWS], 'unexpected time')
        return base(self.name, int(key[3:]))


class References:
    def __init__(self, name):
        self.name = name

    def __truediv__(self, key):
        if key == 'poseguide/refs':
            return G / self.name / 'refs'
        return J / key


def bind(name):
    """Rebind data locations only, for an isolated CLI process. No vendor edits."""
    import gate
    need(name in NAMES and Path(gate.__file__).resolve() == C / 'gate.py', 'gate implementation')
    gate.D = G / name
    gate.E = str(gate.D.relative_to(J))
    gate.J = References(name)
    plan.BASE = gate.BASE = SensorRoots(name)
    gate.STAGES = {'probe': RAWS}
    gate.maskpath = lambda i: mask(name, i)
    gate.validate = validate
    return gate


TURBO = Path('/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo')
PE = Path('/cloud/cloud-s3fs/HypoRender-065-20261219/models/Qwen/Qwen-Image-2.1-PE-I2I')
RECEIPTS = {'pe': J / 'fullq/model_source.json', 'turbo': TURBO / 'download_receipt_20261215.json'}
QPY = Path('/root/autodl-tmp/envs/qwen-image21/bin/python')
LEGACY = J.parent / 'S1_qwen_probe_20261201'
QPATH = (J.parent / 'S1_fixed_reference_108_complete_20261205/code', LEGACY / 'compat', LEGACY / 'runtime')


def resources():
    """Only inspect package paths and signed-off file inventories on the CPU host."""
    import rewrite
    need(QPY.is_file() and all(p.is_dir() for p in QPATH) and
         (QPATH[0] / 'motion_proj/worldsim_v9/reference_inference.py').is_file(), 'runtime path')
    recipe = read(J / 'fullq/fixed/manifest.json')['model_recipe']
    result = {}
    for key, receipt in RECEIPTS.items():
        doc = read(receipt)
        model, revision = ((rewrite.MODEL, rewrite.REV) if key == 'pe' else
                           (recipe['model'], recipe['revision']))
        need(doc['complete'] and (doc['repo'], doc['revision']) == (model, revision), 'wrong model')
        files = doc['files']
        if key == 'pe':
            need(read(J / 'fullq/verified.json') == {r['file']: r['verified_sha256'] for r in files},
                 'PE provenance')
        root = PE if key == 'pe' else TURBO
        need(files and len({r['file'] for r in files}) == len(files), 'inventory')
        for r in files:
            f = root / r['file']
            need(root in f.parents and '..' not in f.parts and len(r['verified_sha256']) == 64 and
                 f.is_file() and f.stat().st_size == r['bytes'], 'asset ' + str(f))
        result[key] = dict(repo=model, revision=revision, receipt=sha(receipt), count=len(files),
                           bytes=sum(x['bytes'] for x in files), verified_now='paths_and_sizes')
    return result


def stage_model(kind, dst):
    """SSD only. Never release, overwrite, or rely on the shared /dev/shm cache."""
    import hashlib
    import shutil
    root = PE if kind == 'pe' else TURBO
    files = read(RECEIPTS[kind])['files']
    need(dst.parent == D and dst.name.startswith('.range_') and dst.resolve() == dst, 'local staging')
    need(shutil.disk_usage(dst).free >= sum(r['bytes'] for r in files) + (8 << 30),
         'insufficient private SSD space, shared caches left untouched')
    for r in files:
        src, out = root / r['file'], dst / r['file']
        need(dst in out.resolve().parents and src.stat().st_size == r['bytes'], 'model input')
        out.parent.mkdir(parents=True, exist_ok=True)
        # A bounded read window keeps FUSE scratch small on low-capacity root filesystems.
        with out.open('xb') as writer:
            while writer.tell() < r['bytes']:
                with src.open('rb') as reader:
                    reader.seek(writer.tell())
                    end = min(r['bytes'], writer.tell() + (768 << 20))
                    while writer.tell() < end:
                        buf = reader.read(min(8 << 20, end - writer.tell()))
                        need(buf, 'short model read')
                        writer.write(buf)
        h = hashlib.sha256()
        with out.open('rb') as f:
            for b in iter(lambda: f.read(8 << 20), b''):
                h.update(b)
        need(h.hexdigest() == r['verified_sha256'], 'model file drift ' + r['file'])
        print('verified private stage', kind, r['file'], flush=True)


def run_qwen(max_attempts, cap):
    import subprocess
    from contextlib import ExitStack
    captured()
    need(resources() == read(SOURCE)['models'], 'model receipts changed')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, QPATH)))
    if not all((G / n / 'probe/prompts' / (stem(i)+'.json')).is_file() for n in NAMES for i in RAWS):
        with tempfile.TemporaryDirectory(prefix='.range_pe_', dir=D) as folder:
            stage_model('pe', Path(folder))
            subprocess.run([QPY, '-Bu', Path(__file__), 'pe', '--gpu'], check=True,
                           env=dict(env, RANGE_PE=folder))
    unresolved = []
    with ExitStack() as stack:
        model = None
        for name in NAMES:
            for i in range(1, max_attempts + 1):
                path = G / name / 'probe' / ('try%02d' % i)
                decision = path / 'decision.json'
                if not decision.exists():
                    generate(name, 'build', i)
                    if model is None:
                        folder = stack.enter_context(tempfile.TemporaryDirectory(prefix='.range_turbo_', dir=D))
                        model = Path(folder)
                        stage_model('turbo', model)
                    args = [QPY, '-Bu', C / 'fresh.py', '--run', path, '--model', model,
                            '--model-receipt', RECEIPTS['turbo'], '--group', 'C', '--cap-gib', cap, '--limit', '4']
                    settings = dict(env, TRI_RESIDENT_LOG=str(path / 'memory.jsonl'))
                    subprocess.run(args + ['--dry-run'], env=settings, check=True)
                    subprocess.run(args, env=settings, check=True)
                generate(name, 'finish', i)
                if read(decision)['ready']:
                    break
            else:
                unresolved.append(name)
    need(not unresolved, 'Qwen rejected, no ReCam handoff ' + str(unresolved))
    admit()


def sources():
    paths = ['cutgate/' + f + '.py' for f in ('plan', 'gate', 'rewrite', 'fresh')]
    paths += ['sensor/service.py', 'sensor/probe_masks.py', 'poseguide/guide.py', 'fullq/bound.py',
              'qlook/a17.py', 'fullq/fixed/a17_fixed.png', 'fullq/fixed/manifest.json',
              'recamguard/gates.py', 'trackerlab/inputs.json', 'trackerlab/diag/range_ready.json',
              'trackerlab/qstudy/range_source.py', 'trackerlab/qstudy/range_qwen.sh']
    return {p: sha(J / p) for p in paths}


def historical_check():
    """Validate the existing CPU readout on an archived pass and two negatives."""
    import gate
    i = 75
    dst = C / 'probe' / 'admitted' / stem(i)
    rec = read(dst / 'receipt.json')
    pred = dst.parents[1] / ('try%02d' % rec['attempt']) / 'groups/C/a17/raw075.png'
    need(rec['approved'] and sha(pred) == rec['prediction_sha256'], 'archived prediction')
    metrics, composed, _ = gate.check(i, gate.q.load_image(pred))
    need(not metrics['reject'] and np.array_equal(composed, gate.q.load_image(dst / 'front.png')),
         'archived gate readout changed')
    canvas = gate.target(i)[2]
    negatives = [gate.check(i, x)[0]['reject'] for x in (canvas, np.full_like(canvas, 127))]
    need(all(negatives), 'negative control accepted')
    return dict(archive_only=True, raw=i, receipt=sha(dst / 'receipt.json'), exact=True,
                reject_copy=negatives[0], reject_flat=negatives[1])


def inventory():
    import cv2
    import range_probe
    from poseguide import guide
    from inputs import triplet
    cv2.setNumThreads(1)
    need(sha(A / 'range_ready.json') == READY, 'range archive changed')
    fixed = read(J / 'fullq/fixed/manifest.json')
    need(fixed['checkpoint_sha256'] == plan.MODEL and fixed['num_inference_steps'] == 8
         and fixed['history_disabled'] and fixed['seed'] == 42, 'turbo recipe')
    replay = historical_check()
    idx = read(T / 'inputs.json')
    expected = json.loads(json.dumps(range_probe.plan()))
    need(expected == read(A / 'range_probe.json'), 'world replay drift')
    frozen = read(A / 'range_ready.json')
    need(frozen['rendered'] and frozen['renderer'] == 'native_35k_gpu', 'renderer')
    saved = {(r['name'], r['raw']): r for r in frozen['rows']}
    need(len(saved) == len(frozen['rows']) == len(expected['rows']), 'missing states')
    for r in expected['rows']:
        seen = saved[r['name'], r['raw']]
        need(all(seen[k] == v for k, v in r.items()), 'state changed')
    heights = guide.height()
    ref = guide.load_reference(heights)
    rows = []
    for name in NAMES:
        gate = bind(name)
        for i in RAWS:
            r = saved[name, i]
            root = base(name, i)
            item = gate.observation(i)
            frame = idx['frames'][i // 5]
            need(sha(root / 'sensor.json') == r['sensor_sha256'] and item['actors'] == r['actors']
                 and item['renderer'] == frozen['renderer'] and item['timestamp_us'] == frame['timestamp_us'],
                 'wrong 35K world')
            orig = saved['origin', i]['variant']
            need(orig['bgr'] == frame['variants']['native']['bgr'], 'zero-shift mismatch')
            files = {}
            for key, view in item['views'].items():
                cam = frame['rig'][key]
                need(view['exposure_s'] == cam['exposure_s'] and all(np.allclose(view[k], cam[k],
                     atol=1e-8, rtol=0) for k in ('K', 'T_map_camera')), 'exposure or rig changed')
                need(view['owner_px']['a17'] == r['owner_px'][key], 'owner mismatch')
                files[key] = (Path(view['path']), view['sha256'])
                need(plan.digest(gate.q.load_image(files[key][0])) == view['rgb_sha256'], 'decoded RGB')
                if key in SIDES:
                    need(r['projection'][key]['in_frame_px'] == 0 and r['owner_px'][key] == 0
                         and view['sha256'] == orig['views'][key]['sha256'], 'audit all cameras')
            need(triplet(files) == r['variant'], 'archived three-camera input')
            front = item['views']['front']
            x, y, yaw = item['actors']['a17']
            cam = np.array(front['T_map_camera'])
            pos = guide.world.rot(yaw).T @ (cam[:2, 3] - [x, y])
            azim = float(np.degrees(np.arctan2(pos[1], -pos[0])))
            need(-4 <= azim <= 32 and r['owner_px']['front'] > 500, 'guide angle or visibility')
            rows.append(dict(r, timestamp_us=item['timestamp_us'], azimuth_deg=round(azim, 5),
                             front_box=front['owner_boxes']['a17'], sensor=str((root / 'sensor.json').relative_to(J))))
            print(name, i, r['owner_px']['front'], round(azim, 3), flush=True)
    for i in RAWS:
        need(saved['gap06', i]['owner_px']['front'] > saved['gap12', i]['owner_px']['front'],
             'incorrect scale direction')
    save(SOURCE, dict(schema='a17.range.source.v1', code=sources(), checkpoint=plan.MODEL,
                      times=RAWS, names=NAMES, replay=replay, models=resources(), source_raw=ref.i,
                      source_azimuth_deg=round(ref.azim, 5), rows=rows, gpu_calls=0,
                      condition='native_35k_front', change='front_a17_owner_only',
                      temporal='independent_single_frame', exposures_checked=24,
                      unchanged_side_images=16, requires_capture=True), mutable=not CAPTURED.exists())
    print('CPU world checks passed. Capture and diffusion pending.', sha(SOURCE))


def case_source():
    frozen = read(SOURCE)
    need(frozen['code'] == sources() and frozen['checkpoint'] == plan.MODEL, 'repeat CPU checks')
    originals = read(A / 'range_ready.json')['rows']
    need(sha(A / 'range_ready.json') == READY, 'range archive')
    rows = frozen['rows']
    need([(r['name'], r['raw']) for r in rows] == [(g, i) for g in NAMES for i in RAWS], 'probe roster')
    for row in rows:
        i, name = row['raw'], row['name']
        match, = [x for x in originals if x['name'] == name and x['raw'] == i]
        need(all(row[k] == v for k, v in match.items()), 'archive drift')
        origin = base(name, i)
        need(sha(origin / 'sensor.json') == row['sensor_sha256'], 'world drift')
        for k, v in row['variant']['views'].items():
            need(sha(origin / (k + '.png')) == v['sha256'], 'source drift')
    return rows


def capture():
    from poseguide import guide
    from types import SimpleNamespace
    sys.path.insert(0, str(J / 'sensor'))
    import probe_masks as pm
    need(Path(pm.s.__file__).resolve() == J / 'sensor/service.py', 'sensor module')
    pm.s.gpu.tempfile = SimpleNamespace(TemporaryDirectory=lambda prefix, dir:
                                       tempfile.TemporaryDirectory(prefix=prefix, dir=D))
    z = guide.height()
    ref = guide.load_reference(z)
    ctx = None
    rows = []
    for row in case_source():
        i, name = row['raw'], row['name']
        gate = bind(name)
        state = gate.observation(i)
        view = state['views']['front']
        p = mask(name, i)
        if not p.exists():
            if ctx is None:
                ctx = pm.s.init()
            need(ctx.frames[i]['timestamp_us'] == row['timestamp_us'], 'sensor clock')
            layers = pm.layers(ctx, dict(raw=i, actors=state['actors']), 'front')
            validate(i, 'front', layers, view)
            p.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
                np.savez(f, **layers)
            os.replace(f.name, p)
        with np.load(p, allow_pickle=False) as layers:
            validate(i, 'front', layers, view)
        camera = guide.Camera(base(name, i) / 'sensor.json', p, z)
        rec, _ = guide.output(camera, ref, G / name / 'refs')
        need(rec['target_azimuth_deg'] == row['azimuth_deg'], 'view changed')
        rows.append(dict(raw=i, name=name, mask=sha(p), proof=sha(G / name / 'refs' / (stem(i)+'.json')),
                         accepted=rec['accepted'], reason=rec['reason'], coverage=rec['coverage'],
                         visible_lamps=rec['visible_lamps'], target_azimuth_deg=rec['target_azimuth_deg']))
    save(D / 'range_guides.json', dict(source=sha(SOURCE), rows=rows))
    need(all(r['accepted'] for r in rows), 'guide rejected, quarantine. Inspect range_guides.json')
    for name in NAMES:
        bind(name).prepare('probe')
    for r in rows:
        path = G / r['name'] / 'probe/input' / stem(r['raw']) / 'request.json'
        r['request'] = sha(path)
    save(CAPTURED, dict(source=sha(SOURCE), guides=sha(D / 'range_guides.json'), rows=rows))


def captured():
    rows = case_source()
    doc = read(CAPTURED)
    need(doc['source'] == sha(SOURCE) and doc['guides'] == sha(D / 'range_guides.json')
         and len(doc['rows']) == len(rows), 'stale layer capture')
    for row, c in zip(rows, doc['rows']):
        i, name = row['raw'], row['name']
        folder = G / name
        need((c['raw'], c['name']) == (i, name) and c['accepted'] and not c['reason'], 'guide')
        need(c['mask'] == sha(mask(name, i)), 'wrong target layer')
        proof = folder / 'refs' / (stem(i) + '.json')
        request = folder / 'probe/input' / stem(i) / 'request.json'
        job, rec = read(request), read(proof)
        need(sha(proof) == c['proof'] == job['proof_sha256'] and sha(request) == c['request']
             and rec['accepted'] and rec['target_archive_sha256'] == c['mask']
             and rec['sensor_sha256'] == row['sensor_sha256'] == job['sensor_sha256']
             and rec['source_raw'] == 10 and rec['source_sha256'] == sha(J / 'fullq/fixed/a17_fixed.png')
             and job['inputs'] == [rec['input_sha256'], rec['reference_sha256']]
             and job['inputs'] == [sha(job['target']), sha(job['reference'])], 'PE input changed')
    return rows


def rewrite_pe():
    import rewrite
    captured()
    rewrite.ROOT = Path(os.environ['RANGE_PE'])
    need(rewrite.ROOT.resolve() == rewrite.ROOT and rewrite.ROOT.parent == D and
         rewrite.ROOT.name.startswith('.range_pe_'), 'private PE stage')
    rewrite.STAGES = {'probe': RAWS}
    for name in NAMES:
        rewrite.D = G / name
        rewrite.call('probe')


def generate(name, action, attempt):
    import rewrite
    captured()
    gate = bind(name)
    for i in RAWS:
        record = read(gate.D / 'probe/prompts' / (stem(i) + '.json'))
        need(record['model'] == rewrite.MODEL and record['revision'] == rewrite.REV
             and record['system_sha256'] == rewrite.SYS and not record['thinking']
             and not record['do_sample'] and record['seed'] == 42, 'PE provenance')
    if action == 'build':
        gate.build('probe', attempt)
    else:
        gate.finalize('probe', attempt)


def admit():
    """Reproduce the archived foreground and recompute both gates before context expansion."""
    from inputs import triplet
    from recamguard.gates import frame
    rows = []
    for source in captured():
        i, name = source['raw'], source['name']
        gate = bind(name)
        root = G / name / 'probe'
        dest = root / 'admitted' / stem(i)
        raw = base(name, i) / 'front.png'
        p, doc = dest / 'front.png', dest / 'receipt.json'
        need(doc.resolve() == doc and p.resolve() == p and raw.resolve() == raw, 'unsafe path')
        r = read(doc)
        need((r['episode'], r['camera'], r['raw']) == (gate.E, 'front', i) and r['approved']
             and r['qwen_steps'] == 8 and r['source_latest_raw'] == i and r['reference_raw'] == 10
             and not r['reject'] and not r['metrics']['reject'] and r['metrics']['outside'] == 0
             and r['sensor_sha256'] == source['sensor_sha256'] and r['input_sha256'] == sha(raw)
             and r['output_sha256'] == sha(p), 'invalid admission')
        step = r['attempt']
        need(type(step) is int and step >= 1, 'attempt')
        path = root / ('try%02d' % step)
        need(r in read(path / 'decision.json')['rows'], 'unregistered approval')
        manifest = read(path / 'manifest.json')
        job, = [j for j in manifest['jobs'] if j['raw'] == i]
        pred = path / job['output']
        b = r['binding']
        need(b == job['new_source_binding'] and b['mode'] == 'production'
             and b['pe_sha256'] == sha(root / 'prompts' / (stem(i) + '.json'))
             and b['input_sha256'] == sha(path / job['primary'])
             and b['fixed_reference_sha256'] == sha(path / manifest['references'][job['layer']])
             and b['proof'] == sha(G / name / 'refs' / (stem(i) + '.json'))
             and sha(pred) == r['prediction_sha256'] and sha(pred.with_suffix('.json')) == r['record_sha256'],
             'generation provenance')
        metrics, im, _ = gate.check(i, gate.q.load_image(pred))
        a, m, *_ = gate.target(i)
        need(not metrics['reject'] and np.array_equal(im, gate.q.load_image(p))
             and np.any(im[m] != a[m]) and np.array_equal(im[~m], a[~m])
             and not frame(a, a, a, im, m)['reject'], 'source gate failed')
        files = {k: (J / v['path'], v['sha256']) for k, v in source['variant']['views'].items()}
        files['front'] = (p, sha(p))
        v = triplet(files)
        need(all(v['views'][k] == source['variant']['views'][k] for k in SIDES), 'changed side images')
        card = dict(raw=i, case=name, timestamp_us=source['timestamp_us'], camera='front',
                    sensor=source['sensor_sha256'], native=sha(raw), source=sha(p), condition=sha(raw),
                    owner=gate.observation(i)['views']['front']['owner_sha256'], admission=sha(doc), attempt=step)
        recam = dict(raw=i, source=str(p), condition=str(raw), source_sha256=sha(p),
                     condition_sha256=sha(raw), binding=card)
        rows.append(dict(source, qwen=v, recam_input=recam))
    save(ADMITTED, dict(schema='a17.range.admitted.v1', captured=sha(CAPTURED), rows=rows,
                        recam_context=1, recam_grid=121, recam_readout=60, recam_steps=12, recam_seed=0))
    print('Verified 8 Qwen triplets. ReCam pending.', sha(ADMITTED))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('preflight', 'capture', 'qwen', 'pe', 'build', 'finish', 'admit'),
                   default='preflight', nargs='?')
    p.add_argument('--max-attempts', type=int, default=3)
    p.add_argument('--cap', choices=('7.5', '21'), default='7.5')
    p.add_argument('--name', choices=NAMES)
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    a = p.parse_args()
    need(__debug__ and D == J / 'trackerlab/qstudy', 'check environment')
    if a.action in ('capture', 'qwen', 'pe'):
        need(a.gpu and Path('/dev/nvidia0').is_char_device(), 'requires explicit GPU run')
    if a.action == 'preflight':
        inventory()
    elif a.action == 'capture':
        capture()
    elif a.action == 'qwen':
        need(a.max_attempts > 0, 'attempts')
        run_qwen(a.max_attempts, a.cap)
    elif a.action == 'pe':
        rewrite_pe()
    elif a.action == 'admit':
        admit()
    else:
        need(a.name in NAMES and a.attempt > 0, 'case and attempt required')
        generate(a.name, a.action, a.attempt)


if __name__ == '__main__':
    main()
