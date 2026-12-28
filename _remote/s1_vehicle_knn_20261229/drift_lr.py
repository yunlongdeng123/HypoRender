"""Scene 065. Read-only, UID-paired audit of B0 (low LR) vs B1 (+body 3-NN).

Use drivingeditor/bin/python -Bu drift_lr.py [600|2000|5000 ...].
With --check, verify input metadata, seed geometry and frozen diagnostics on CPU.
No arguments processes all three snapshots. 600 is smoke, not a formal sample.
"""
import argparse
import inspect
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
import numpy as np
from scipy.special import expit
from scipy.spatial import cKDTree
import torch

B = Path(__file__).resolve().parent
D = B.parent/'s1_vehicle_density_20261228'
sys.path.insert(0, str(D))
sys.dont_write_bytecode=True
import seed_lineage as seed
import usage as u
from offsets import centers

J = seed.J.parents[1]/B.name
assert B==u.B and J==u.J
FROZEN={600:'067c80a176db55398e18449fce0bb10212bc04c9ffaa9b283b8fd8934efe2255',
    2000:'102ffa1109117291497b2b3f6c5ebea6650fe109e8adffec6964fc61abb43c8e',
    5000:'749b9e6df356effd2e57d45f3e52a54bdcf75eaf00df13494d3e610d5713dc9d'}
PHASES = {600: ('short_600', 'test_R'), 2000: ('formal_2k', 'formal_R'), 5000: ('formal_5k', 'formal_SH')}
CFG = json.loads((seed.D/'config_C.json').read_bytes())
EARLY = json.loads((D/'early.json').read_bytes())
assert __debug__ and not torch.cuda.is_initialized()
assert EARLY['centers'] == seed.digest(D/'offsets.py')
assert EARLY['runtime'] == seed.digest(seed.D/'engine/scene/gaussian_model.py')
torch.set_num_threads(1)


def q(v, decimals=6):
    return np.round(np.percentile(v, [10, 50, 90]), decimals).tolist() if len(v) else []


def n(m):
    return int(np.count_nonzero(m))


def alias(a):
    return 'all' if a is None else 'a'+str(a-1)


def draws(job, step):
    # Ignore appended rows when inspecting a completed milestone in an ongoing run.
    phases = ['test_R'] if step == 600 else ['formal_R'] + (['formal_SH'] if step > 2000 else [])
    first = json.loads((job/phases[0]/'init_applied.json').read_bytes())['before_parameters']
    trace = []
    changes = []
    initial = total = 672078
    for phase in phases:
        with (job/phase/'steps.jsonl').open() as f:
            for line in f:
                v = json.loads(line)
                assert v['step'] == len(trace)+1 and v['raw'] % 5 != 4
                trace.append((v['step'], v['raw'], v['camera_name'], v['time_shift']))
                if total != v['dynamic_points']:
                    changes.append([v['step'], v['dynamic_points']])
                    total = v['dynamic_points']
                if len(trace) == step:
                    break
    assert len(trace) == step
    return dict(init=first, n=step, trace_sha256=hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
                initial_count=initial, final_count=total, count_changes=changes)


def unpack(path, step, mult, t0, stamp, scale):
    z, h, receipt = seed.load_state(path)
    assert z['step'] == step
    v = z['dynamic']
    state = z['local']['dynamic']
    lr, = [g['lr'] for g in v[14]['param_groups'] if g['name'] == 'xyz']
    init = CFG['position_lr_init']*mult
    frac = min(step/CFG['position_lr_max_steps'], 1.)
    expected = float(np.exp(np.log(init)*(1-frac) + np.log(CFG['position_lr_final'])*frac))
    assert abs(lr-expected) < 1.e-9, (step, lr, expected)
    uid = z['unique_rows']['dynamic']['uid'].numpy().ravel()
    tags = v[18].detach().numpy().ravel()
    born = state['birth'].numpy().ravel()
    line = v[14]['sgcm_lineage_v1']['lineage_ids'].numpy().ravel()
    assert len(np.unique(uid)) == len(uid)
    assert (line >= 0).all() and (line < len(t0)).all() and np.array_equal(t0[line], tags)
    orig = born == 0
    assert (orig == (uid < len(t0))).all() and np.array_equal(uid[orig], line[orig])
    fixtime = v[7].detach().numpy().ravel()
    assert np.isfinite(fixtime).all()
    split = fixtime != stamp[line]
    assert not np.any(split & orig)
    fields = dict(uid=uid, tags=tags, born=born, line=line, split=split,
                  x=v[1].detach().numpy()/scale, sig=np.exp(v[4].detach().numpy()).max(1)/scale*100,
                  conf=state['confidence'].numpy().ravel(), alpha=expit(v[6].detach().numpy().ravel()))
    assert all(len(a) == len(uid) and np.isfinite(a).all() for a in fields.values())
    info = dict(checkpoint=h, receipt=receipt, step=step, position_lr_init=init, lr=lr,
                lr_cm=100*lr/scale, count=len(uid), next_uid=int(z['unique_rows']['dynamic']['next_uid']),
                rejected=int(state['rejected_births']))
    return fields, info


def stats(shift, near, alpha, conf, sig):
    return dict(n=len(shift), displacement_cm=q(100*shift, 3), nearest_cm=q(100*near, 3),
                moved_over_50cm=n(shift>.5), farther_20cm=n(near>.2),
                conf=q(conf), eligible=n(conf>=.55), alpha=q(alpha), near1=n(abs(alpha-.01)<.001),
                above5=n(alpha>.05), belowHalf=n(alpha<.005), belowCut=n(alpha<1/255),
                sigma_cm=q(sig), over10cm=n(sig>10), far_low_conf=n((near>.2)&(conf<.55)))


def measure(job, step, mult, seedset):
    t0, stamp, xyz, scale = seedset
    phase, stage = PHASES[step]
    assert mult==1
    p = job/stage/f'complete_{step:06d}.pt'
    f, info = unpack(p, step, mult, t0, stamp, scale)
    gc.collect()
    trace = draws(job, step)
    assert trace['final_count'] == info['count']
    info['training'] = trace
    alpha, conf, sig = [f[k] for k in ('alpha', 'conf', 'sig')]
    uid, tags, born, line, split, pos = [f[k] for k in ('uid', 'tags', 'born', 'line', 'split', 'x')]
    shift = np.linalg.norm(pos-xyz[line], axis=1)
    near = np.empty(len(uid), dtype='d')
    original = born == 0
    actors = {}
    for a in [*CFG['dynamic_actor_ids'], None]:
        key = alias(a)
        w = tags == a if a is not None else np.ones(len(tags), bool)
        s = t0 == a if a is not None else np.ones(len(t0), bool)
        if a is not None:
            near[w] = cKDTree(xyz[s]).query(pos[w], k=1, workers=1)[0]
        assert (near[w] <= shift[w]+1.e-5).all()
        o = w & original
        rows = stats(shift[w], near[w], alpha[w], conf[w], sig[w])
        roots, counts = np.unique(line[w], return_counts=True)
        steps, births = np.unique(born[w], return_counts=True)
        rows.update(seed=n(s), net=n(w)-n(s), born=n(w)-n(o), lost_original=n(s)-n(o),
                    original=stats(shift[o], near[o], alpha[o], conf[o], sig[o]),
                    birth={str(int(k)):int(m) for k,m in zip(steps,births)},
                    split_marker=n(w & split), roots=len(roots), max_family=int(counts.max()) if len(counts) else 0)
        actors[key] = rows
    for k in ('n', 'seed', 'born', 'lost_original', 'split_marker', 'roots'):
        assert sum(v[k] for a,v in actors.items() if a!='all') == actors['all'][k]
    info['actors'] = actors
    # Index original rows by immutable seed ID. Never compare new row IDs across methods.
    idx = uid[original]
    cache = np.full((len(t0), 5), np.nan, dtype='d')
    for j, col in enumerate((100*shift, 100*near, alpha, conf, sig)):
        cache[idx,j] = col[original]
    print(stage, step, mult, info['lr_cm'], info['count'], actors['a17']['original'], flush=True)
    return info, cache


def pair(t0, a, b):
    out = {}
    first = np.isfinite(a[:,0])
    second = np.isfinite(b[:,0])
    both = first & second
    for k in [*CFG['dynamic_actor_ids'], None]:
        s = t0 == k if k is not None else np.ones(len(t0), bool)
        w = both & s
        row = dict(n=n(w), seed=n(s), only_L05=n(first & ~second & s), only_K05=n(second & ~first & s),
                   neither=n(~first & ~second & s))
        assert row['n']+row['only_L05']+row['only_K05']+row['neither'] == row['seed']
        for j,field in enumerate(('displacement_cm', 'nearest_cm', 'alpha', 'conf', 'sigma_cm')):
            x, y = a[w,j], b[w,j]
            row[field] = dict(L05=q(x), K05=q(y), delta=q(y-x), lower=n(y<x), higher=n(y>x))
        out[alias(k)] = row
    return dict(order=['L05','K05'],actors=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('steps', type=int, nargs='*')
    parser.add_argument('--check', action='store_true', help='Check baseline only without writing output.')
    opt = parser.parse_args()
    steps = opt.steps or list(PHASES)
    if any(i not in PHASES for i in steps):
        parser.error('Choose 600, 2000 or 5000.')
    # Keep the same canonicalization and run the pinned KNN in one CPU thread.
    source=inspect.getsource(seed.knn)
    assert source.count('workers=2')==1
    ns=dict(vars(seed))
    exec(source.replace('workers=2','workers=1'),ns)
    original=seed.knn
    try:
        seed.knn=ns['knn']
        init=centers()
    finally:
        seed.knn=original
    assert len(init[0])==672078 and abs(init[-1]-EARLY['model_per_m'])<1.e-10
    for step in steps:
        oldfile=u.B12/f'drift_{step}.json'
        assert seed.digest(oldfile)==FROZEN[step]
        historical=u.read(oldfile)
        b0=historical['L05']
        phase,stage=PHASES[step]
        base=u.J12/('test' if step==600 else 'L05')/'job'
        chk=base/stage/f'complete_{step:06d}.pt'
        sidecar=Path(str(chk)+'.json')
        assert chk.stat().st_size==u.read(sidecar)['bytes'] and seed.digest(sidecar)==b0['receipt']
        assert u.read(sidecar)['sha256']==b0['checkpoint'] and draws(base,step)==b0['training']
        assert historical['step']==step and historical['phase']==phase
        if opt.check:
            # No large tensor load is necessary for this preflight.
            delta=pair(np.array([18,18,18]),np.array([[1.]*5,[2.]*5,[np.nan]*5]),
                       np.array([[.5]*5,[np.nan]*5,[2.]*5]))['actors']['a17']
            assert delta['n']==delta['only_L05']==delta['only_K05']==1
            print('DRIFT_REFERENCE_OK',step,b0['checkpoint'],flush=True)
            continue
        provenance,_=u.scale_init(smoke=step==600)
        baseline,old=measure(base,step,1,init)
        assert baseline['checkpoint']==b0['checkpoint']
        for key,actor in baseline['actors'].items():
            for field in ('n','birth','original','conf','alpha','sigma_cm','roots'):
                assert actor[field]==b0['actors'][key][field],(key,field)
        gc.collect()
        job=J/('test' if step==600 else 'K05')/'job'
        candidate,new=measure(job,step,1,init)
        for key in ('init','trace_sha256','n'):
            assert baseline['training'][key]==candidate['training'][key],key
        assert baseline['checkpoint']!=candidate['checkpoint']
        result=dict(schema='vehicle_knn_drift.v1',step=step,formal=step!=600,phase=phase,
            model_per_m=init[-1],actor_scale=provenance,
            sources={p.name:seed.digest(p) for p in (Path(__file__),B/'usage.py',D/'early.json',
                D/'offsets.py',D/'seed_lineage.py',seed.D/'engine/scene/gaussian_model.py',oldfile)},
            note=historical['note']+' A is historical Z. L05 and K05 are method labels including the separate 600-step smoke. Paired changes are K minus L for common surviving originals only.',
            A=historical['A'],L05=baseline,K05=candidate,paired=pair(init[0],old,new))
        assert not torch.cuda.is_initialized()
        u.write(B/f'drift_{step}.json',result)
        del old,new,baseline,candidate
        gc.collect()


if __name__=='__main__':
    main()
