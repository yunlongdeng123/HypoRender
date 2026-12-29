"""Paired time-block intervals for staged runs. Use after factor.py 5 4 or 10 4.

Run with CUDA_VISIBLE_DEVICES='' and one BLAS thread. Use --write to persist
uncertainty_<step>_<n>.json, otherwise print JSON and do not touch the disk.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DIRS = ('s1_vehicle_lr_20261228', 's1_vehicle_knn_20261229',
        's1_vehicle_staged_20261229', 's1_vehicle_joint_20261229')
ARMS = ['B0', 'B1', 'B2', 'B1+B2']
CONTRASTS = {
    'knn': [-1, 1, 0, 0],
    'stage': [-1, 0, 1, 0],
    'joint_vs_stage': [0, 0, -1, 1],
    'joint_vs_knn': [0, -1, 0, 1],
    'joint_vs_base': [-1, 0, 0, 1],
    'interaction': [1, -1, -1, 1],
}
DRAWS = 5000
SEED = 65
BLOCKS = 20


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(step, n):
    src = HERE / f'compare_{step}_{n}.json'
    ref = json.loads(src.read_bytes())
    tags = [f'{t}{step:02d}' for t in 'LKPQ'[:n]]
    assert ref['arms'] == ARMS[:n] and ref['tags'] == tags
    assert ref['step'] == step * 1000
    sources = {}
    def load(path):
        key = path.relative_to(ROOT).as_posix()
        sources[key] = sha(path)
        assert sources[key] == ref['sources'][key]
        return json.loads(path.read_bytes())
    qualities, geometries = [], []
    for i, tag in enumerate(tags[1:], 1):
        d = ROOT / DIRS[i]
        q = load(d / ('quality_lr.json' if step == 5 else f'quality_lr_{tag}.json'))
        g = load(d / f'stage_geometry_{tag}.json')
        assert q['step'] == ref['step']
        assert q['order'][:2] == g['order'] == [tags[0], tag]
        assert g['checkpoints'] == [ref['checkpoints'][j] for j in (0, i)]
        assert g['checkpoints'] == [q['checkpoints'][k] for k in g['order']]
        assert len(q['rows']) == 377 and len(g['rows']) == 54
        qualities.append(q['rows'])
        geometries.append(g['rows'])

    def join(groups, id_fields, measures):
        rows = []
        for entries in zip(*groups):
            r = entries[0]
            item = {k: r[k] for k in id_fields}
            assert all(all(e[k] == v for k, v in item.items()) for e in entries)
            assert r['raw'] in range(4, 199, 5)
            item['block'] = r['raw'] // 10
            for key in measures:
                assert all((key in e) == (key in r) for e in entries)
                if key not in r:
                    continue
                first = r[key][0]
                for e in entries:
                    val = e[key][0]
                    if first is None or val is None:
                        assert val is first
                    else:
                        assert abs(val - first) < 2e-5
                item[key] = [first] + [e[key][1] for e in entries]
            rows.append(item)
        assert len({r[id_fields[0]] for r in rows}) == len(rows)
        return rows
    crop = join(qualities, ('key', 'actor', 'raw', 'camera', 'n', 'xyxy'), ('crop_lpips',))
    geo = join(geometries, ('name', 'actor', 'raw', 'pair', 'n'), ('px', 'good', 'residual'))
    return ref, src, sources, crop, geo


def block_totals(rows, values):
    out = np.zeros((BLOCKS,) + values.shape[1:])
    np.add.at(out, [r['block'] for r in rows], values)
    return out


def weights(count_by_actor):
    # Ordinary bootstrap, conditioned on observing all actors. Reject a whole
    # block draw for every arm/metric rather than silently changing actor IDs.
    rng = np.random.default_rng(SEED)
    candidates = rng.multinomial(BLOCKS, np.full(BLOCKS, 1.0 / BLOCKS), size=DRAWS * 3)
    valid = np.flatnonzero((candidates @ count_by_actor > 0).all(axis=1))[:DRAWS]
    assert len(valid) == DRAWS
    # Positive weights avoid conditioning. This second interval is sensitivity
    # to the block resampling rule, not another independent experiment.
    bb = np.random.default_rng(SEED + 1).dirichlet(np.ones(BLOCKS), size=DRAWS)
    w = np.vstack((np.ones(BLOCKS), candidates[valid], bb))
    return w, int(valid[-1] + 1 - DRAWS)


def estimate(step, n):
    ref, src, sources, crops, geo = collect(step, n)
    actors = sorted({r['actor'] for r in crops}, key=lambda a: int(a[1:]))
    assert len(actors) == 15 and set(actors) == set(ref['lpips_by_actor'])
    assert {r['block'] for r in crops} == set(range(BLOCKS))
    groups = [[r for r in crops if r['actor'] == a] for a in actors]
    count = np.column_stack([block_totals(g, np.ones(len(g))) for g in groups])
    w, rejected = weights(count)
    contrasts = {k: v[:n] for k, v in CONTRASTS.items() if not any(v[n:])}
    mat = np.array(list(contrasts.values())).T
    stats = {}
    def ratio(rows, numerator, denominator):
        num = block_totals(rows, np.asarray(numerator, dtype=float))
        den = block_totals(rows, np.asarray(denominator, dtype=float))
        assert num.shape == (BLOCKS, n) and den.shape == (BLOCKS,)
        assert np.count_nonzero(den) >= 1 and np.all(w @ den > 0)
        return (w @ num) / (w @ den)[:, None]

    def add(key, rows, draws, lower=True, denom=None, unit='LPIPS'):
        factor = 1 if denom is None else 100 / denom
        values = draws * (1 if denom is None else 100)
        np.testing.assert_allclose(values[0], np.asarray(ref['metrics'][key]) * factor,
                                   rtol=0, atol=1e-9)
        assert np.isfinite(values).all()
        delta = values @ mat * (-1 if lower else 1)
        blocks = sorted({r['block'] for r in rows})
        assert len(blocks) >= 5
        intervals = {}
        for j, name in enumerate(contrasts):
            d = delta[:, j]
            if n == 4 and name != 'joint_vs_base':
                assert abs(d[0] - ref['interaction'][key][name] * factor) < 1e-9
            intervals[name] = dict(
                gain=float(d[0]),
                ci95=np.percentile(d[1:1+DRAWS], [2.5, 97.5]).tolist(),
                dirichlet95=np.percentile(d[1+DRAWS:], [2.5, 97.5]).tolist())
        stats[key] = dict(rows=len(rows), blocks=blocks, denominator=denom,
                          lower_better=lower, gain_unit=unit, values=values[0].tolist(),
                          contrasts=intervals)

    # Actor averages use raw observation frequencies inside each actor, then
    # exactly 1/15 for each vehicle, in the point estimate and every draw.
    macro = np.zeros((len(w), n))
    for a, rows in zip(actors, groups):
        d = ratio(rows, [r['crop_lpips'] for r in rows], np.ones(len(rows)))
        np.testing.assert_allclose(d[0], ref['lpips_by_actor'][a], rtol=0, atol=1e-9)
        macro += d / len(actors)
    add('lpips_actor', crops, macro)
    add('lpips_observation', crops,
        ratio(crops, [r['crop_lpips'] for r in crops], np.ones(len(crops))))
    paired = [r for r in geo if 'px' in r]
    assert len(paired) == 48 and sum(r['n'] for r in paired) == 6359
    shared = [r for r in paired if None not in r['px']]
    assert len(shared) == ref['common']
    add('offset', shared, ratio(shared, [r['px'] for r in shared], np.ones(len(shared))),
        unit='px')
    add('residual', geo, ratio(geo, [r['residual'] for r in geo], np.ones(len(geo))),
        unit='RGB_255')
    for key in ('success', 'le2'):
        ok = [[p is not None and (key == 'success' or p <= 2) for p in r['px']] for r in paired]
        add(key, paired, ratio(paired, ok, np.ones(len(paired))), False, len(paired), 'pp')
    for key in ('good', 'excluding_079'):
        rows = [r for r in paired if key == 'good' or r['name'] != '079_FR_a3']
        total = sum(r['n'] for r in rows)
        assert total == (6359 if key == 'good' else 6046)
        add(key, rows, ratio(rows, [r['good'] for r in rows], [r['n'] for r in rows]),
            False, total, 'pp')
    return dict(step=step * 1000, arms=ARMS[:n], checkpoints=ref['checkpoints'],
                script=sha(Path(__file__)), reference={src.name: sha(src)}, sources=sources,
                method=dict(draws=DRAWS, seed=SEED, blocks=BLOCKS, rejected=rejected,
                            actor_support={a: dict(rows=len(g), blocks=sorted({r['block'] for r in g}))
                                           for a, g in zip(actors, groups)},
                            coefficients=contrasts, sensitivity_seed=SEED+1,
                            pairing="Shared raw//10 block counts across arms, cameras, metrics and vehicles. "
                                    "Condition multinomial draws on observing all 15 actors. "
                                    "Use the 2.5 and 97.5 percentiles for ci95. "
                                    "dirichlet95 uses strictly positive Dirichlet(1,...,1) weights.",
                            signs="Positive means improvement. Rate values are percent and gains percentage points. "
                                  "Multiply coefficients by -1 for lower-better metrics.",
                            aggregation="Mean crop LPIPS per actor, then equal actor weights. "
                                        "Offset uses only joint successes. "
                                        "Depth uses a ratio of total good rays to total rays. "
                                        "excluding_079 drops only 079_FR_a3.",
                            scope="Within-scene time variability at fixed checkpoints. "
                                  "No resampling of training seeds or vehicles."),
                metrics=stats)


def main():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', type=int, choices=(5, 10))
    parser.add_argument('n', type=int, choices=(2, 3, 4))
    parser.add_argument('--write', action='store_true')
    a = parser.parse_args()
    result = estimate(a.step, a.n)
    s = json.dumps(result, allow_nan=False, indent=1, ensure_ascii=False) + '\n'
    if a.write:
        path = HERE / f'uncertainty_{a.step}_{a.n}.json'
        if path.exists():
            assert path.read_text() == s
        else:
            with path.open('x') as f:
                f.write(s)
        print(path.name, sha(path))
    else:
        print(s, end='')


if __name__ == '__main__':
    main()
