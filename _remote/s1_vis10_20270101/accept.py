"""Score V10 with the frozen G10 evaluator and prior Omni40 observations. Use drivingeditor/bin/python -IBu.

--preflight   replay one timestamp and dry-run all reductions without output
--run         compute V10 score blocks in parallel, resume exact blocks, reduce
--verify      rehash the sources, blocks and both aggregate files, no writes

The shared evaluator is imported, never edited. The entry point for a new run
is separate from the read-only G10 evidence, even for interrupted scoring.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from types import SimpleNamespace

G = Path('/root/HypoRender/_remote/s1_geometry_20261231')
N = Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
X = N / 'vis10'
OUT = X / 'score'
SOURCE = Path(__file__).resolve()
ADAPTER = SOURCE.with_name('render10.py')
PINS = {
    G/'render_new.py': '4b2b6416590e1ed6308b083e523e025ee4cde2741e77fcc5aba76860322295a8',
    G/'score_scan.py': 'fa86f5e0d1496fc4e6c6745aef321e5d97ba4033db77328bab99406b11c302bb',
    G/'compare_scan.py': '7e463db9b70d29850ea552b776be22b823442bf7b3976b95c604a46cc412bb0f',
    N/'score/summary.json': '61807ca92086d523928c1e0e030141657b50b6b22a3bdbf2bac0e1d3d4714b7f',
    N/'cohort/keys.json': 'acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f',
    N/'PAUSE_AFTER_STAGE': '328a69237e0a25796ab4f9d1265ceede00b1491806bf3178363bc8c4a5af0636',
    N/'STOP_AT_10000.json': 'f2db438715123e41a4bf4e3f14f2d6847b3fdd48237e0dc166aabb2626a3467b',
}
G10 = '97902ed241ba3bd4ef31b126e096882320d700edf5fd6f9498dfd8906ccd2e32'
TARGET = 'target_lpips'


def room():
    for folder in ('/', N, X if X.exists() else N):
        assert shutil.disk_usage(folder).free > 10_200_000_000


def require(obj, **expected):
    for key, value in expected.items():
        assert obj[key] == value and type(obj[key]) is type(value), (key, obj[key], value)


def bindings(manifest, base, proof, done, pins):
    path = X / 'fit/10000/complete_010000.pt'
    h = manifest['checkpoint']
    assert h != G10 and len(bytes.fromhex(h)) == 32
    same = ['code', 'pins', 'runtime', 'script', 'views_path', 'views_sha', 'cameras']
    # The physical renderer is frozen. The new entry point owns only the
    # isolated output location, run identity and its training-state binding.
    require(base, code=PINS[G/'render_new.py'], checkpoint=G10)
    require(manifest, adapter=pins['adapter'], status='PASS', step=10000, tag='V10', views=597, training_views=597,
            checkpoint_path=str(path), physical=True, legacy_front=False, training_split='all_597',
            calibrated=False, corrected=False, optimizer_updates=0, resolution=[960, 640],
            **{k: base[k] for k in same})
    require(proof, code=PINS[G/'render_new.py'], adapter=pins['adapter'],
            status='PASS', step=10000, checkpoint=h, tag='V10', updates=0, smoke=False,
            views=597, manifest=pins['manifest'], dense=pins['dense'], checkpoint_path=str(path))
    require(done, adapter=pins['adapter'], status='GPU_COMPLETE', step=10000, checkpoint=h, manifest=pins['manifest'],
            proof=pins['proof'])
    assert len(manifest['files']) == 597 and set(base['files']) == set(manifest['files'])
    assert any(r['rgb'] != base['files'][k]['rgb'] for k, r in manifest['files'].items())


def dump(name, obj, verify):
    room()
    path = OUT / name
    assert OUT.resolve() == OUT and path.parent == OUT and path.resolve() == path
    data = (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode()
    if verify or path.exists():
        assert path.read_bytes() == data, path
    else:
        with tempfile.NamedTemporaryFile(dir=OUT, suffix='.tmp') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
    return hashlib.sha256(data).hexdigest()


def init():
    global sc, cmp, e
    room()
    for path, pin in PINS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pin, path
    sys.path.insert(0, str(G))
    import score_scan as sc
    import compare_scan as cmp
    from score_scan import e
    assert Path(sc.__file__) == G/'score_scan.py' and Path(cmp.__file__) == G/'compare_scan.py'
    old = sc.context(SimpleNamespace(test=False, verify=True))
    ref = e.read(N/'score/summary.json')
    assert ref['provenance']['fingerprint'] == old['id'] and old['contract']['checkpoint'] == G10
    assert old['out'] == N/'score' and old['tag'] == 'G10'
    return old, ref


def production(old, verify):
    paths = dict(manifest=X/'V10/manifest.json', dense=X/'V10_contributions.json',
                 proof=X/'V10.json', done=X/'done.json', adapter=ADAPTER)
    pins = {k: e.sha(v) for k, v in paths.items()}
    manifest = e.read(paths['manifest'])
    bindings(manifest, e.read(N/'F10/manifest.json'), e.read(paths['proof']), e.read(paths['done']), pins)
    directory, keys, files, binding = e.source(X/'V10', old['scene'])
    assert directory == X/'V10' and keys == e.ALL and files == manifest['files']
    require(binding, source_manifest=pins['manifest'], checkpoint=manifest['checkpoint'], step=10000)
    dense = e.read(paths['dense'])
    require(dense, checkpoint=manifest['checkpoint'], views=597, updates=0)
    assert len(dense['rows']) == 597
    assert manifest['checkpoint'] not in {h['evidence']['checkpoint'] for h in old['historical'].values()}
    contract = dict(old['contract'], model='V10', status='V10_10K', checkpoint=manifest['checkpoint'],
                    manifests=dict(old['contract']['manifests'], V10=pins['manifest']),
                    prior=old['id'], receipts=pins, adapter=e.sha(SOURCE),
                    locks={str(path): h for path, h in PINS.items()})
    assert OUT.resolve() == OUT
    if not verify:
        OUT.mkdir(exist_ok=True)
    assert OUT.is_dir()
    return dict(old, id=sc.seal(contract), tag='V10', out=OUT, verify=verify,
                contract=contract, sources={'V10': (directory, files)})


def network(ctx):
    sys.path.insert(0, str(e.H/'init_eval'))
    import photo as ph
    assert Path(ph.__file__) == e.H/'init_eval/photo.py'
    assert ph.vis.WEIGHTS == ctx['historical']['I10']['weights']
    assert ph.torch.get_num_threads() == ph.torch.get_num_interop_threads() == 1
    return ph.vis.network(), ph


def worker(ctx, slot, count):
    assert 0 <= slot < count <= 5
    net = None
    for path, raws in sc.groups(ctx)[slot::count]:
        room()
        if path.exists():
            sc.read_block(ctx, path, raws)
            continue
        t = time.monotonic()
        if net is None:
            net, ph = network(ctx)
        with ph.torch.no_grad():
            doc = sc.capture(ctx, raws, net, ph)
        assert not ph.torch.cuda.is_initialized()
        doc['sha256'] = sc.seal(doc)
        dump(path.name, doc, False)
        print('BLOCK', path.name, round(time.monotonic()-t, 2), sc.photo.resources(), flush=True)


def merge(trial, docs, obs, align, blocks, tag):
    """Join only after checking image identity, mask, crop, beams and unchanged support."""
    assert tag not in docs and len(trial['frames']) == len(docs['G10']['images']) == 597
    assert len(trial['objects']) == len(obs) == 2517
    assert len(trial['registration']) == len(align) == 606
    for new, old in zip(trial['frames'], docs['G10']['images']):
        require(new, **{k: old[k] for k in ('raw', 'camera', 'gt_rgb', 'ssim_centers')})
        assert new['background']['pixels'] == old['background']['pixels']
        new['background'] = dict(old['background'], **{tag: new['background'][tag]})
    for new, old in zip(trial['objects'], obs):
        assert new['index'] == old['index'] and sc.metadata(new['scores']) == sc.metadata(old['scores'])
        assert ('outside' in new) == ('outside' in old)
        if 'outside' in new:
            assert new['outside']['pixels'] == old['outside']['pixels']
            old['outside'][tag] = new['outside'][tag]
    for new, old in zip(trial['registration'], align):
        require(new, **{k: old[k] for k in ('raw', 'actor', 'beam_sha', 'pair', 'beams')})
        for grid in sc.GRIDS:
            assert new[grid]['real'] == old[grid]['real']
            old[grid][tag] = new[grid][tag]
    docs[tag] = dict(images=trial['frames'], objects=[r['scores'] for r in trial['objects']])
    return docs, obs, align, blocks


def cohorts(docs, models, keys, tag):
    """Frozen memberships, matched region IDs, original per-car and per-observation weights."""
    labels = ['G10', tag, 'Omni40']
    tables = {k: {cmp.key(o): o for o in docs[k]['objects']} for k in labels}
    support = [cmp.key(x) for x in keys]
    assert len(support) == len(set(support)) == 2079
    for x in keys:
        observations = [tables[k][cmp.key(x)] for k in labels]
        assert all(sc.metadata(o) == sc.metadata(observations[0]) and
                   o['pixels_480'] == x['pixels_480'] for o in observations)
    def stats(batch):
        assert batch
        result = dict(n=len(batch), models={})
        for label in labels:
            rows = [tables[label][cmp.key(x)] for x in batch]
            assert all(math.isfinite(r[TARGET]) for r in rows)
            result['models'][label] = e.avg(rows, cmp.OBJ)
        return result
    hard = [x for x in keys if x['group'] == 'left_only']
    paired = [x for x in keys if x['group'] == 'left_paired']
    fast = [x for x in keys if x['fast']]
    assert len(hard) == len(paired) == 75 and len(fast) == 555
    assert Counter(x['actor'] for x in hard) == {'a10': 30, 'a1': 27, 'a23': 10, 'a19': 8}
    counts = Counter(x['actor'] for x in keys)
    assert len(counts) == 14
    groups = dict(left_only=hard, left_paired=paired, fast=fast,
                  fast_rest=[x for x in fast if x['group'] != 'left_only'])
    result = {k: stats(v) for k, v in groups.items()}
    result['left_only']['by_actor'] = {a: stats([x for x in hard if x['actor'] == a])
                                      for a in sorted({x['actor'] for x in hard})}
    result['lpips'] = {}
    for k in labels[:2]:
        def part(rows):
            return math.fsum((tables[k][cmp.key(x)][TARGET]-tables['Omni40'][cmp.key(x)][TARGET])
                             / counts[x['actor']] / len(counts) for x in rows)
        expected = models[k]['common14']['actors_equal'][TARGET]-models['Omni40']['common14']['actors_equal'][TARGET]
        assert abs(expected-part(keys)) < 1e-12
        result['lpips'][k] = dict(actor_equal_gap=expected, hard_contribution=part(hard),
                                  remainder=expected-part(hard))
    result['keys'] = PINS[N/'cohort/keys.json']
    return result


def assemble(old, ref, ctx, replay=False):
    docs, obs, align, old_blocks = cmp.collect(old)
    assert old_blocks == ref['provenance']['blocks']
    tag = ctx['tag']
    blocks = {'prior_summary': PINS[N/'score/summary.json']}
    if replay:
        assert tag == 'G10_REPLAY'
        trial = copy.deepcopy(dict(frames=docs['G10']['images'], objects=obs, registration=align))
        for frame in trial['frames']:
            frame['background'][tag] = frame['background']['G10']
        for record in trial['objects']:
            if 'outside' in record:
                record['outside'][tag] = record['outside']['G10']
        for record in trial['registration']:
            for grid in sc.GRIDS:
                record[grid][tag] = record[grid]['G10']
    else:
        assert tag == 'V10'
        trial = dict(frames=[], objects=[], registration=[])
        for path, raws in sc.groups(ctx):
            doc = sc.read_block(ctx, path, raws)
            sc.verify_frames(ctx, doc)
            blocks[path.name] = e.sha(path)
            for k in trial:
                trial[k].extend(doc[k])
    data = merge(trial, docs, obs, align, blocks, tag)
    summary = cmp.assemble(ctx, *data)
    assert summary['model'] == tag
    for baseline in ('G10', 'Omni40'):
        pair = summary['pairs'][tag + '_minus_' + baseline]
        for metric in ('target_lpips', 'context_lpips', 'target_psnr', 'target_ssim_y'):
            delta = pair['common14'][metric]['delta']
            lhs = summary['models'][tag]['common14']['actors_equal'][metric]
            rhs = summary['models'][baseline]['common14']['actors_equal'][metric]
            assert math.isclose(delta, lhs-rhs, rel_tol=0., abs_tol=1e-10)
    for model, locked in ref['models'].items():
        assert summary['models'][model] == locked, model
    extra = cohorts(docs, summary['models'], e.read(N/'cohort/keys.json'), tag)
    return summary, extra


def preflight(old, ref):
    # One real timestamp checks all three native decoders, LPIPS and object masks.
    single = dict(old, sources={'G10': old['sources']['G10']})
    net, ph = network(single)
    with ph.torch.no_grad():
        got = sc.capture(single, [154], net, ph)
    assert not ph.torch.cuda.is_initialized()
    path, raws = sc.groups(old)[15]
    assert e.sha(path) == ref['provenance']['blocks'][path.name]
    block = sc.read_block(old, path, raws)
    expected = {r['index']: r['scores'] for r in block['objects'] if r['scores']['raw'] == 154}
    assert len(got['objects']) == len(expected) > 0
    for row in got['objects']:
        sc.same_scores(row['scores'], expected[row['index']], cmp.OBJ)
    for frame, base in zip(got['frames'], [f for f in block['frames'] if f['raw'] == 154]):
        assert frame['gt_rgb'] == base['gt_rgb'] and frame['background']['G10'] == base['background']['G10']
        sc.same_scores(frame, base, cmp.WHOLE)
    ctx = dict(old, tag='G10_REPLAY', contract=dict(old['contract'], status='TEST_ONLY'))
    summary, extra = assemble(old, ref, ctx, replay=True)
    assert summary['models']['G10_REPLAY'] == summary['models']['G10']
    assert extra['lpips']['G10_REPLAY'] == extra['lpips']['G10']
    print('G10_REPLAY_PASS', len(got['objects']), extra['left_only']['models']['G10'][TARGET],
          extra['lpips']['G10'], sc.photo.resources(), flush=True)


def main():
    assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ('preflight', 'run', 'verify'):
        modes.add_argument('--'+name, action='store_true')
    modes.add_argument('--worker', type=int, nargs=2, metavar=('SLOT', 'COUNT'))
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    room()
    cores = sorted(os.sched_getaffinity(0))
    if not args.preflight:
        assert not Path('/dev/nvidia0').exists()
    if args.run:
        count = min(args.jobs, len(cores))
        assert 1 <= count <= 5
        assert OUT.resolve() == OUT and X.is_dir()
        tasks = []
        for k in range(count):
            cmd = [sys.executable, '-IBu', str(SOURCE), '--worker', str(k), str(count)]
            tasks.append(subprocess.Popen(cmd))
        codes = [task.wait() for task in tasks]
        assert not any(codes), codes
    if args.worker:
        os.sched_setaffinity(0, {cores[args.worker[0]]})
    old, ref = init()
    if args.preflight:
        return preflight(old, ref)
    ctx = production(old, args.verify)
    if args.worker:
        return worker(ctx, *args.worker)
    summary, extra = assemble(old, ref, ctx)
    digest = dump('summary.json', summary, args.verify)
    extra['summary_sha256'] = digest
    sidecar = dump('cohorts.json', extra, args.verify)
    print('VERIFIED' if args.verify else 'SCORED', digest, sidecar, sc.photo.resources(), flush=True)


if __name__ == '__main__':
    main()
