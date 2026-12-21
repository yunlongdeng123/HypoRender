"""Controlled front-source extension for raw059..066. No new images for raw067..080.

The original L1 positions, native and cleaned images, clocks, and ReCam conditions
are immutable. Generate all eight Qwen inputs with one temporal gate. In particular
the old raw060 independent probe never fills a skipped frame in this trajectory.
"""
from pathlib import Path
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
import argparse
import os
import subprocess
import sys
import tempfile
import numpy as np

D = Path(__file__).resolve().parent
J = D.parent.parent
sys.path[:0] = [str(J / 'recamguard'), str(J / 'cutgate'), str(J)]
import guard as g
import range_source as shared
import plan
from plan import read, sha, save, need, stem

HERE = D / 'window_diff'
PREFIX = HERE / 'prefix'
TIMES = list(range(59, 67))
SHORT = list(range(67, 81))
SOURCE = D / 'window_source.json'
CAPTURED = D / 'window_captured.json'
ADMITTED = D / 'window_admitted.json'
INDEX_SHA = '879c80b20c3ecc0cf12c76525837d31c08deb16b083154cb096070454c261791'
SHORT_SHA = '22ec13c0e6b1ed1de750a30044bd0e51cec02bb255b1e21acf51507abf933329'


def mask(i):
    need(i in TIMES, 'prefix time')
    if i == 60:
        return plan.maskpath(i)
    return HERE / 'masks' / stem(i) / 'front.npz'


def code():
    files = [D / 'window_source.py', D / 'window_qwen.sh', D / 'range_source.py',
             *[J / 'cutgate' / (f+'.py') for f in ('plan', 'gate', 'rewrite', 'fresh')],
             *[J / f for f in ('poseguide/guide.py', 'fullq/bound.py', 'qlook/a17.py',
                'fullq/fixed/manifest.json', 'fullq/fixed/a17_fixed.png', 'sensor/service.py',
                'sensor/probe_masks.py', 'recamguard/guard.py', 'recamguard/gates.py')]]
    return {str(p.relative_to(J)):sha(p) for p in files}


def state(i, maps):
    """Use the real cleaned L1 receipt, but load the new validated target layers privately."""
    b = g.state(i, load_maps=False)
    rec = plan.observation(i)
    need(rec == b['receipt'] and rec['road_atlas']['history'] == [0, i-1], 'sensor contract')
    view = rec['views']['front']
    native, clean = g.rgb(b['native']), g.rgb(b['clean'])
    need(plan.digest(native) == view['native_rgb_sha256'] and plan.digest(clean) == view['rgb_sha256'],
         'front RGB mismatch')
    if maps:
        with np.load(mask(i), allow_pickle=False) as z:
            plan.validate(i, 'front', z, view)
            m = z['owner'] == 18
            dep = z['depth'][m]
            need(np.array_equal(z['rgb'], native) and np.isfinite(dep).all() and (dep > 0).all(), 'layers')
        need(np.array_equal(native[m], clean[m]), 'road pass touched a17')
        b['mask'] = m
    return b


def short_inputs():
    check = J / 'cutgate/short/validated.json'
    need(sha(check) == SHORT_SHA and read(check)['ready'], 'new short stage')
    for i in SHORT:
        b = g.binding('short', i)
        need(b['card']['admission'] == read(check)['admission'][stem(i)], 'short changed')
        yield b


class RefRoot:
    def __truediv__(self, key):
        return HERE / 'refs' if key == 'poseguide/refs' else J / key


@contextmanager
def gate_scope():
    """Route the original gate to private output. Preserve its temporal checks."""
    import gate
    need(gate.BASE == g.L and gate.E == 'work/diff115/L1' and gate.validate is plan.validate,
         'use a fresh window_qwen.sh process')
    old = gate.D, gate.J, gate.STAGES, gate.maskpath
    try:
        gate.D, gate.J = HERE, RefRoot()
        gate.STAGES, gate.maskpath = {'prefix': TIMES}, mask
        yield gate
    finally:
        gate.D, gate.J, gate.STAGES, gate.maskpath = old


def preflight():
    need(sha(D.parent / 'inputs.json') == INDEX_SHA and sha(g.L / 'rollout.json') ==
         read(D.parent / 'inputs.json')['rollout'], 'wrong rollout')
    states = read(g.L / 'rollout.json')['states']
    rows = []
    for i in TIMES:
        b = state(i, i == 60)
        rec = b['receipt']
        view = rec['views']['front']
        old = states[i]
        need(old['raw'] == i and rec['actors'] == old['actors'] and old['sensor']['receipt'] == b['sensor']
             and old['sensor']['rgb'] == [rec['views'][k]['rgb_sha256'] for k in
                 ('front_left', 'front', 'front_right')], 'wrong state or camera')
        rows.append(dict(raw=i, card=b['card'], owner_px=view['owner_px']['a17'], depth=view['depth_sha256'],
                         box=view['owner_boxes']['a17'], capture=i != 60,
                         existing_mask=sha(mask(i)) if i == 60 else None))
    short, last = [], None
    for b in short_inputs():
        check, last = g.inspect_input(b, last)
        need(not check['reject'], 'short gate failed')
        short.append(b['card'])
    g.consecutive([dict(raw=v['raw'], card=v, condition=v['clean'], clean=v['clean'])
                   for v in [x['card'] for x in rows] + short[:9]])
    # Validate the existing Qwen result as wiring evidence only. Generate it
    # anew as the second item of the contiguous prefix when the GPU is present.
    b = g.binding('probe', 60)
    need(b['card']['sensor'] == rows[1]['card']['sensor'] and not g.inspect_input(b)[0]['reject'], 'probe')
    old = read(J / 'poseguide/refs/raw060.json')
    need(old['accepted'] and old['target_archive_sha256'] == sha(mask(60)) and
         old['sensor_sha256'] == b['sensor'], 'reference')
    report = dict(schema='a17.window.source.v1', rows=rows, short=short, code=code(), index=INDEX_SHA,
                  models=shared.resources(), checkpoint=plan.MODEL, raw060_probe=b['card']['admission'],
                  new_masks=[i for i in TIMES if i != 60], pe_and_qwen=TIMES,
                  conditions='cleaned_L1', endpoints=[75, 80], grid=121, readout=68,
                  gpu_calls=0, cross_boundary='pending actual raw066 and archived raw067')
    save(SOURCE, report, mutable=not CAPTURED.exists())
    print('8 states fixed, 7 masks to capture. Frozen short verified raw067..080.', sha(SOURCE))


def frozen():
    s = read(SOURCE)
    need(s['code'] == code() and s['checkpoint'] == plan.MODEL and s['index'] == INDEX_SHA and
         s['pe_and_qwen'] == TIMES and s['new_masks'] == [i for i in TIMES if i != 60] and
         s['rows'][1]['existing_mask'] == sha(mask(60)), 'repeat window preflight')
    need([r['raw'] for r in s['rows']] == TIMES, 'incomplete prefix')
    for row in s['rows']:
        i = row['raw']
        need(sha(g.L / stem(i) / 'sensor.json') == row['card']['sensor'] and
             sha(g.L / stem(i) / 'front.png') == row['card']['clean'], 'input changed')
    return s


def capture():
    """Capture only the native front features, using the actors of the exact L1 state."""
    from poseguide import guide
    sys.path.insert(0, str(J / 'sensor'))
    import probe_masks as pm
    need(Path(pm.s.__file__).resolve() == J / 'sensor/service.py', 'service')
    pm.s.gpu.tempfile = SimpleNamespace(TemporaryDirectory=lambda prefix, dir:
                                       tempfile.TemporaryDirectory(prefix=prefix, dir=D))
    frozen()
    z = guide.height()
    ref = guide.load_reference(z)
    ctx = None
    rows = []
    for i in TIMES:
        path = mask(i)
        if not path.exists():
            need(i != 60, 'missing frozen mask')
            rec = plan.observation(i)
            if ctx is None:
                ctx = pm.s.init()
            need(ctx.frames[i]['timestamp_us'] == rec['timestamp_us'], 'time mismatch')
            layers = pm.layers(ctx, dict(raw=i, actors=rec['actors']), 'front')
            plan.validate(i, 'front', layers, rec['views']['front'])
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                np.savez(tmp, **layers)
            os.replace(tmp.name, path)
        b = state(i, True)
        camera = guide.Camera(b['root'] / 'sensor.json', path, z)
        rec, _ = guide.output(camera, ref, HERE / 'refs')
        if i == 60:
            need(read(HERE / 'refs/raw060.json') == read(J / 'poseguide/refs/raw060.json'), 'projection control changed')
        rows.append(dict(raw=i, mask=sha(path), sensor=b['sensor'], accepted=rec['accepted'],
                         reason=rec['reason'], proof=sha(HERE / 'refs' / (stem(i)+'.json')),
                         angle=rec['target_azimuth_deg'], coverage=rec['coverage']))
    save(HERE / 'guides.json', rows)
    need(all(r['accepted'] for r in rows), 'guide rejected, see window_diff/guides.json')
    with gate_scope() as gate:
        gate.prepare('prefix')
    for row in rows:
        row['request'] = sha(PREFIX / 'input' / stem(row['raw']) / 'request.json')
    save(CAPTURED, dict(source=sha(SOURCE), rows=rows))


def captured():
    frozen()
    doc = read(CAPTURED)
    need(doc['source'] == sha(SOURCE) and [r['raw'] for r in doc['rows']] == TIMES, 'capture changed')
    jobs = read(PREFIX / 'input/jobs.json')
    need([r['raw'] for r in jobs] == TIMES, 'PE jobs')
    for item, job in zip(doc['rows'], jobs):
        i = item['raw']
        p = PREFIX / 'input' / stem(i)
        ref = HERE / 'refs' / (stem(i)+'.png')
        proof = read(ref.with_suffix('.json'))
        need(item['accepted'] and not item['reason'] and proof['accepted'] and
             proof['target_archive_sha256'] == item['mask'] == sha(mask(i)) and
             proof['source_raw'] == 10 and proof['source_sha256'] == sha(J / 'fullq/fixed/a17_fixed.png') and
             proof['sensor_sha256'] == item['sensor'] == job['sensor_sha256'] == sha(g.L / stem(i) / 'sensor.json') and
             sha(ref.with_suffix('.json')) == item['proof'] == job['proof_sha256'] and
             sha(p / 'request.json') == item['request'] and read(p / 'request.json') == job and
             (job['target'], job['reference']) == (str(p / 'target.png'), str(ref)) and
             job['inputs'] == [sha(job['target']), sha(ref)] == [proof['input_sha256'], proof['reference_sha256']],
             'stale guide ' + stem(i))


def pe():
    import rewrite
    captured()
    rewrite.ROOT = Path(os.environ['WINDOW_PE'])
    need(rewrite.ROOT.resolve() == rewrite.ROOT and rewrite.ROOT.parent == D and
         rewrite.ROOT.name.startswith('.range_window_pe_'), 'private PE stage')
    rewrite.D = HERE
    rewrite.STAGES = {'prefix': TIMES}
    rewrite.call('prefix')


def pe_record(i):
    import rewrite
    request = PREFIX / 'input' / stem(i) / 'request.json'
    job = read(request)
    path = PREFIX / 'prompts' / (stem(i)+'.json')
    t = read(path)
    need(t['model'] == rewrite.MODEL and t['revision'] == rewrite.REV and
         t['system_sha256'] == rewrite.SYS and not t['thinking'] and not t['do_sample'] and
         t['seed'] == 42 and t['raw'] == i and t['request_sha256'] == sha(request) and
         t['request'] == job['request'] and t['inputs'] == job['inputs'], 'PE lineage')
    return sha(path)


def qwen(cap, max_attempts):
    """One prefix, eight independent PE calls. Subsequent tries only regenerate gate failures."""
    captured()
    need(shared.resources() == read(SOURCE)['models'], 'weight receipt drift')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, shared.QPATH)))
    if not all((PREFIX / 'prompts' / (stem(i)+'.json')).is_file() for i in TIMES):
        with tempfile.TemporaryDirectory(prefix='.range_window_pe_', dir=D) as folder:
            shared.stage_model('pe', Path(folder))
            subprocess.run([shared.QPY, '-Bu', Path(__file__), 'pe', '--gpu'], check=True,
                           env=dict(env, WINDOW_PE=folder))
    for i in TIMES:
        pe_record(i)
    with gate_scope() as gate, ExitStack() as stack:
        model = None
        for n in range(1, max_attempts+1):
            path = PREFIX / ('try%02d' % n)
            decision = path / 'decision.json'
            if not decision.exists():
                gate.build('prefix', n)
                if model is None:
                    model = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.range_window_turbo_', dir=D)))
                    shared.stage_model('turbo', model)
                args = [shared.QPY, '-Bu', J / 'cutgate/fresh.py', '--run', path, '--model', model,
                        '--model-receipt', shared.RECEIPTS['turbo'], '--group', 'C', '--cap-gib', cap,
                        '--limit', str(len(TIMES))]
                opts = dict(env, TRI_RESIDENT_LOG=str(path / 'memory.jsonl'))
                subprocess.run(args + ['--dry-run'], check=True, env=opts)
                subprocess.run(args, check=True, env=opts)
            gate.finalize('prefix', n)
            if read(decision)['ready']:
                break
        else:
            raise RuntimeError('prefix gate failed. No ReCam handoff.')
    admit()


def candidate(i):
    """Revalidate the same artifacts as recamguard.binding with the private prefix storage."""
    b = state(i, True)
    dest = PREFIX / 'admitted' / stem(i)
    p, doc = dest / 'front.png', dest / 'receipt.json'
    need(doc.resolve() == doc and p.resolve() == p, 'unexpected symlink')
    r = read(doc)
    g.require_candidate(r, b, p)
    need(r['source_latest_raw'] == i and not r['reject'] and not r['metrics']['reject']
         and r['metrics']['outside'] == 0, 'candidate alarm')
    step = PREFIX / ('try%02d' % r['attempt'])
    manifest = read(step / 'manifest.json')
    job, = [x for x in manifest['jobs'] if x['raw'] == i]
    pred = step / job['output']
    bind = r['binding']
    ref = HERE / 'refs' / (stem(i)+'.json')
    req = read(PREFIX / 'input' / stem(i) / 'request.json')
    need(bind == job['new_source_binding'] and bind['mode'] == 'production' and
         bind['proof'] == sha(ref) == req['proof_sha256'] and bind['pe_sha256'] == pe_record(i) and
         [sha(step / job['primary']), sha(step / manifest['references'][job['layer']])] ==
         req['inputs'] == [bind['input_sha256'], bind['fixed_reference_sha256']] and
         manifest['num_inference_steps'] == 8 and manifest['history_disabled'] and
         manifest['checkpoint_sha256'] == plan.MODEL and manifest['seed'] == 41+r['attempt'] and
         sha(pred) == r['prediction_sha256'] and sha(pred.with_suffix('.json')) == r['record_sha256'],
         'prediction provenance')
    # A previously generated item may have waited for an earlier frame's second attempt.
    need(any(r in read(f)['rows'] for f in PREFIX.glob('try*/decision.json')), 'unregistered admission')
    b.update(source=p, condition=b['clean'])
    b['card'].update(source=sha(p), condition=sha(b['clean']), admission=sha(doc), attempt=r['attempt'])
    return b, pred, r


def binding(i):
    """Return a guard-compatible entry. Refuse even a good isolated frame without seam approval."""
    need(i in TIMES and __debug__, 'wrong scope')
    a = read(ADMITTED)
    need(a['ready'] and a['capture'] == sha(CAPTURED) and a['source'] == sha(SOURCE)
         and a['short'] == sha(J / 'cutgate/short/validated.json') == SHORT_SHA and
         [t['raw'] for t in a['rows']] == TIMES + SHORT and not any(t['reject'] for t in a['rows']),
         'prefix release')
    captured()
    b, _, _ = candidate(i)
    need(a['rows'][i-TIMES[0]]['card'] == b['card'], 'different prefix')
    return b


def admit():
    """Replay all 22 frames including the 066 -> 067 transition; never rewrite short."""
    captured()
    decisions = [read(f) for f in PREFIX.glob('try*/decision.json')]
    cleared = [d for d in decisions if d['ready'] and not d['failed'] and not d['waiting']]
    need(len(cleared) == 1 and [r['raw'] for r in cleared[0]['rows']] == TIMES, 'no complete prefix')
    rows, prior, history = [], None, None
    with gate_scope() as gate:
        for i in TIMES:
            b, pred, rec = candidate(i)
            metrics, im, prior = gate.check(i, gate.q.load_image(pred), prior)
            need(rec == cleared[0]['rows'][i - TIMES[0]] and not metrics['reject']
                 and np.array_equal(im, g.rgb(b['source'])), 'foreground reproduction')
            check, history = g.inspect_input(b, history)
            rows.append(dict(raw=i, card=b['card'], time=check['time'], reject=check['reject']))
    for b, card in zip(short_inputs(), read(SOURCE)['short']):
        need(b['card'] == card, 'frozen short changed')
        check, history = g.inspect_input(b, history)
        rows.append(dict(raw=b['raw'], card=card, time=check['time'], reject=check['reject']))
    need([t['raw'] for t in rows] == TIMES+SHORT and all(
        90000 <= y['card']['timestamp_us']-x['card']['timestamp_us'] <= 110000
        for x,y in zip(rows,rows[1:])), 'time discontinuity')
    failed = [r['raw'] for r in rows if r['reject']]
    out = dict(schema='a17.window.admitted.v1', rows=rows, source=sha(SOURCE), capture=sha(CAPTURED),
               short=SHORT_SHA, failed=failed, ready=not failed, seam=rows[len(TIMES)]['time'])
    if failed:
        save(HERE / 'rejected.json', out)
        raise RuntimeError('seam or temporal gate rejected '+str(failed))
    save(ADMITTED, out)
    print('22 sources verified including 066 to 067.', sha(ADMITTED))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', nargs='?', choices=('preflight','capture','qwen','pe','admit'), default='preflight')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--cap', choices=('7.5', '21'), default='7.5')
    p.add_argument('--max-attempts', type=int, default=3)
    a = p.parse_args()
    need(__debug__ and shared.J == g.J == J and plan.BASE == g.L, 'check runtime')
    if a.action in ('capture', 'qwen', 'pe'):
        need(a.gpu and Path('/dev/nvidia0').is_char_device(), 'explicit GPU call required')
    if a.action == 'preflight':
        preflight()
    elif a.action == 'capture':
        capture()
    elif a.action == 'qwen':
        need(a.max_attempts > 0, 'attempts')
        qwen(a.cap, a.max_attempts)
    elif a.action == 'pe':
        pe()
    else:
        admit()


if __name__ == '__main__':
    main()
