"""Direct matched comparison on the same held views and road probes.

Run with hyporender-cpu using python -B b6_compare.py --check to exercise
the K -> P path without writes. python -B b6_compare.py 5 --write uses the
P -> U results and writes b6_compare_5.json. Repeat with 10 for 10K.
"""
from pathlib import Path
import argparse
import os
import sys
import json
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'staged'))
import numpy as np
import uncertainty as un
import factor as f
import stage_geometry as sg

U = f.P.parent / 's1_vehicle_b6_20261229'


def load_arm(directory, tag, sources):
    def get(kind):
        suffix = '' if kind == 'quality_lr' and tag.endswith('05') else '_' + tag
        path = directory / (kind + suffix + '.json')
        sources[str(path.relative_to(f.R))] = f.digest(path)
        return f.read(path)
    g, q, w, d = map(get, ('stage_geometry', 'quality_lr', 'whole', 'rescue_road'))
    assert g['status'] == d['status'] == w['status'] == 'PASS'
    assert g['order'] == w['order'] == d['order'] == q['order'][:2] == ['L' + tag[1:], tag]
    assert g['checkpoints'] == w['checkpoints'] == d['checkpoints'] == [q['checkpoints'][k] for k in g['order']]
    assert g['inputs'] == w['inputs'] == d['inputs'] == [q['inputs'][k] for k in g['order']]
    assert d['stage_geometry'] == f.digest(directory / f'stage_geometry_{tag}.json')
    capture = f.Capture(directory, tag, g['checkpoints'][1])
    capture.info = capture.m
    assert f.digest(capture.root / 'manifest.json') == g['inputs'][1]
    assert capture.m['tag'] in (tag, str(q['step']))
    assert capture.m['step'] == q['step'] == int(tag[1:]) * 1000
    assert capture.m['optimizer_updates'] == 0 and capture.m.get('formal', True)
    assert w['views'] == 117 and w['resolution'] == [960, 640]
    assert len(g['rows']) == 54 and len(g['static_rows']) == 73 and len(q['rows']) == 377
    return capture, g, q, w, d


def paired(data, key):
    return f.joined(data, key)[1:]


def matched(rows, fields):
    assert len(rows[0]) == len(rows[1])
    seen = set()
    for pair in zip(*rows):
        a, b = pair
        assert all(a[k] == b[k] for k in fields)
        assert a[fields[0]] not in seen and a['raw'] in range(4, 199, 5)
        seen.add(a[fields[0]])
        yield pair


def project(gs, arms):
    bank, regs, static, actors = {}, {}, [], []
    for group, output in [('rows', actors), ('static_rows', static)]:
        for pair in matched([g[group] for g in gs], ('name', 'raw', 'actor', 'pair', 'appearance_samples')):
            a, b = pair
            r = dict(a, block=a['raw'] // 10)
            for k in ('mae', 'residual'):
                r[k] = paired(pair, k)
            if group == 'rows':
                assert a['n'] == b['n'] == f.FIXED[r['name']]['usable']
                assert ('px' in a) == ('px' in b) == (a['n'] >= 30)
            if 'px' in r:
                name = r['name']
                bank[name] = v = f.prior.rays(f.FIXED[name], arms)
                scores = f.prior.stats(v)
                for k in ('px', 'good', 'failure'):
                    r[k] = paired(pair, k)
                assert scores['n'] == r['n'] and scores['good'] == r['good']
                r['status'] = [sg.state(p) for p in r['px']]
                solo = (v['solo_alpha'][:, :, 0, :] >= .5)
                ref = v['ref'][:, :, None]
                close = (np.abs(v['solo_z'][:, :, 0, :] - ref) <= .15 + .025 * ref)
                r['solo_good'] = (solo & close).all(axis=1).sum(0).tolist()
                regs[name] = {k:r[k] for k in ('px', 'good', 'solo_good', 'failure', 'status')}
                regs[name]['rays'] = r['n']
            output.append(r)
    assert len(regs) == 48 and sum(x['rays'] for x in regs.values()) == 6359
    groups, fixed = {}, {}
    for name in gs[0]['groups']:
        selected = [r for r in actors if name in ('all', r['pair'], r['actor'])
                    or (name == 'without_a19' and r['actor'] != 'a19')]
        groups[name] = group = sg.agg(selected, bank)
        baseline = [g['groups'][name] for g in gs]
        for key in ('eligible', 'units', 'rays'):
            assert group[key] == baseline[0][key] == baseline[1][key]
        for key in ('good', 'covered', 'solo_good', 'success', 'le2', 'residual'):
            np.testing.assert_allclose(group[key], paired(baseline, key), rtol=0, atol=1.e-10)
    groups['excluding_079'] = sg.agg([r for r in actors if r['name'] != '079_FR_a3'], bank)
    assert groups['excluding_079']['rays'] == 6046
    for name in ('all', 'LF', 'FR'):
        fixed[name] = sg.appearance([r for r in static if name in ('all', r['pair'])])
    return actors, regs, groups, fixed


def intervals(crops, actors, groups):
    cars = sorted({r['actor'] for r in crops}, key=lambda a:int(a[1:]))
    assert len(cars) == 15 and len(crops) == 377
    by_car = {a:[r for r in crops if r['actor'] == a] for a in cars}
    support = np.column_stack([un.block_totals(v, np.ones(len(v))) for v in by_car.values()])
    weights, rejected = un.weights(support)

    def ratio(rows, field, count=None):
        num = un.block_totals(rows, np.asarray([r[field] for r in rows], dtype=float))
        den = un.block_totals(rows, np.asarray([r[count] if count else 1 for r in rows], dtype=float))
        den = (weights @ den)[:, None]
        num = weights @ num
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den>0)

    def estimate(samples, lower=True, unit='LPIPS'):
        valid = np.isfinite(samples).all(axis=1)
        assert valid[0] and valid[un.DRAWS+1:].all()
        assert np.all(np.isfinite(samples[valid]))
        if unit == 'pp':
            samples = samples * 100
        d = (samples[:, 1] - samples[:, 0]) * (-1 if lower else 1)
        return dict(values=samples[0].tolist(), lower_better=lower, gain_unit=unit, gain=float(d[0]),
                    valid_draws=int(valid[1:1+un.DRAWS].sum()),
                    ci95=np.nanpercentile(d[1:1+un.DRAWS], [2.5, 97.5]).tolist(),
                    dirichlet95=np.percentile(d[1+un.DRAWS:], [2.5, 97.5]).tolist())

    p = {a:ratio(v, 'crop_lpips') for a, v in by_car.items()}
    result = dict(lpips_actor=estimate(np.mean(list(p.values()), axis=0)),
                  lpips_observation=estimate(ratio(crops, 'crop_lpips')),
                  lpips_actor_without_a19=estimate(np.mean([v for a,v in p.items() if a != 'a19'], axis=0)))
    for name in ('all', 'LF', 'FR', 'without_a19', 'excluding_079'):
        rows = [r for r in actors if name in ('all', r['pair'])
                or (name == 'without_a19' and r['actor'] != 'a19')
                or (name == 'excluding_079' and r['name'] != '079_FR_a3')]
        eligible = [r for r in rows if 'px' in r]
        common = [r for r in eligible if None not in r['px']]
        assert len(common) == groups[name]['common']
        prefix = '' if name == 'all' else name + '.'
        for r in eligible:
            r['success'] = [x is not None for x in r['px']]
            r['le2'] = [x is not None and x <= 2 for x in r['px']]
        for k in ('good', 'solo_good', 'success', 'le2'):
            beam = k in ('good', 'solo_good')
            s = estimate(ratio(eligible, k, 'n' if beam else None), False, 'pp')
            den = groups[name]['rays' if beam else 'eligible']
            np.testing.assert_allclose(s['values'], np.array(groups[name][k]) * 100 / den)
            result[prefix+k] = s
        if common:
            result[prefix+'offset'] = estimate(ratio(common, 'px'), unit='px')
            np.testing.assert_allclose(result[prefix+'offset']['values'], groups[name]['px_mean'])
        result[prefix+'residual'] = estimate(ratio(rows, 'residual'), unit='RGB_255')
    result['excluding_079'] = result['excluding_079.good']
    method = dict(seed=un.SEED, draws=un.DRAWS, rejected=rejected, blocks=un.BLOCKS,
                  resampling='Shared raw//10 multinomial block draws retaining all 15 actors. '
                             'For a subset with zero denominator, skip that draw for both arms. '
                             'Dirichlet positive-weight sensitivity uses seed+1. Equal actor weights. '
                             'Percentile intervals reflect held time blocks at fixed checkpoints.',
                  direction='Positive gains are improvements. Rate values are percent and gains are percentage points.')
    return {a:v[0].tolist() for a,v in p.items()}, result, method


def compare(step, check=False):
    keys = [('B1', f.K, 'K'), ('B2', f.P, 'P')] if check else [('B2', f.P, 'P'), ('B6', U, 'U')]
    tags = [k + f'{step:02d}' for _, _, k in keys]
    sources = {}
    arms, gs, qs, ws, ds = zip(*(load_arm(d, t, sources) for (_, d, _), t in zip(keys, tags)))
    assert gs[0]['inputs'][0] == gs[1]['inputs'][0]
    assert gs[0]['checkpoints'][0] == gs[1]['checkpoints'][0]
    assert arms[0].m['plan'] == arms[1].m['plan']
    assert ds[0]['witnesses'] == ds[1]['witnesses']
    for data in (qs, ws):
        assert data[0]['weights'] == data[1]['weights'] and data[0]['rgb'] == data[1]['rgb']
    checkpoints = paired(gs, 'checkpoints')
    assert len(set(checkpoints + gs[0]['checkpoints'][:1])) == 3
    crops = []
    for pair in matched([q['rows'] for q in qs], ('key', 'actor', 'raw', 'camera', 'xyxy', 'n')):
        a = pair[0]
        crops.append(dict(actor=a['actor'], block=a['raw']//10, crop_lpips=paired(pair, 'crop_lpips')))
    rows, regs, groups, fixed = project(gs, arms)
    per, ci, method = intervals(crops, rows, groups)
    for i, q in enumerate(qs):
        assert abs(ci['lpips_actor']['values'][i] - q['summary']['actor_mean']['crop_lpips']['means'][1]) < 2.e-6
    raw079 = f.a3(arms)
    for key in ('good', 'solo_good'):
        assert raw079[key] == regs['079_FR_a3'][key]
    road = sg.roads(arms)
    assert road['visible']['n'] == 890 and road['deleted']['n'] == 33607
    for key in ('visible', 'static', 'delete', 'deleted'):
        for k in ('good', 'covered'):
            assert road[key][k] == paired([g['road'][key] for g in gs], k)
    whole = {}
    for cam in ws[0]['summary']:
        whole[cam] = {}
        for k in ('psnr', 'ssim_y', 'lpips'):
            r = [w['summary'][cam][k] for w in ws]
            assert all(v['n'] == (117 if cam == 'all' else 39) for v in r)
            whole[cam][k] = paired(r, 'mean')
    allg = groups['all']
    m = dict(whole['all'], **{k:allg[k] for k in ('good','covered','success','le2','solo_good','residual')},
             lpips_actor=ci['lpips_actor']['values'], lpips_observation=ci['lpips_observation']['values'],
             offset=allg['px_mean'], p95=allg['px_p95'], a3_079=raw079['good'],
             excluding_079=groups['excluding_079']['good'], static_residual=fixed['all']['residual'],
             road=road['visible']['good'], deleted_covered=road['deleted']['covered'], deleted_good=road['deleted']['good'])
    for a in ('a3', 'a7', 'a9', 'a17'):
        m['lpips_'+a] = per[a]
    if check:
        reference = f.read(f.HERE / f'compare_{step}_3.json')
        assert reference['tags'][1:] == tags and reference['checkpoints'][1:] == checkpoints
        assert all(reference['sources'][k] == v for k, v in sources.items())
        for k in m:
            if k not in ('offset', 'p95'):
                np.testing.assert_allclose(m[k], reference['metrics'][k][1:], atol=1e-10, rtol=0)
        common = [r['px'][1:] for r in reference['registration'].values() if None not in r['px'][1:]]
        np.testing.assert_allclose(m['offset'], np.mean(common, axis=0))
        np.testing.assert_allclose(m['p95'], np.percentile(common, 95, axis=0))
    return dict(step=step*1000, arms=[b for b, _, _ in keys], tags=tags, checkpoints=checkpoints,
                inputs=paired(gs, 'inputs'), sources=sources, status='CHECK' if check else 'PASS',
                code={Path(p).name:f.digest(Path(p)) for p in (__file__, f.__file__, sg.__file__, un.__file__)},
                metrics=m, delta={k:v[1]-v[0] for k,v in m.items()},
                delta_definition='Raw second minus first. Use intervals.gain for benefit-oriented signs.',
                common=allg['common'], registration=regs, lpips_by_actor=per, groups=groups, static=fixed,
                road=road, raw079=raw079, whole=whole, intervals=ci, method=method)


if __name__ == '__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=(5,10), type=int, nargs='?')
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check and args.write or not args.check and args.step is None:
        parser.error('Use --check without --write, or specify a completed P/U step.')
    for step in ([args.step] if args.step else (5,10)):
        x = compare(step, args.check)
        if args.write:
            f.save(HERE / f'b6_compare_{step}.json', x)
        if args.check or args.write:
            json.dumps(x, allow_nan=False)
            print(x['status'], x['tags'], x['common'], x['intervals']['lpips_actor'], x['metrics']['good'], flush=True)
        else:
            print(json.dumps(x, allow_nan=False, indent=1))
