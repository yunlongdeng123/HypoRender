"""Left-front static RGB retrieval on the 20 early held views, CPU only.

Run hyporender-cpu/bin/python -B vegetation.py [--self] in the remote experiment.
No checkpoint, training, rendered-depth input, or target RGB enters point selection.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import history_pair as hp

HERE = Path(__file__).resolve().parent
HELD = tuple(range(4, 100, 5))
TRAIN = tuple(i for i in range(199) if i % 5 != 4)
CAM = 'CAM_FRONT_LEFT'
CLASSES = ('vegetation', 'other_static')


def load_view(i):
    v = h.g.V[i, CAM]
    lab, sta, _, sem = h.masks(v)
    dep = h.g.check(v['depth'], v['input_sha256']['depth'])
    with np.load(io.BytesIO(dep), allow_pickle=False) as z:
        depth = z['depth']
    assert depth.shape == sta.shape == sem.shape == (320, 480)
    assert np.array_equal(sta, (lab == 0) & (sem < 10))
    return (np.asarray(v['T_source_world_from_camera']), np.asarray(v['K']),
            sta, sem, depth, h.rgb(v)[:, :, ::-1])


def collect(folders):
    """Summarize every pixel in each native domain before any reprojection."""
    rows, sites = [], []
    for i in HELD:
        pose, K, sta, sem, dep, gt = load_view(i)
        images = [h.png(d / f'{i:03d}_{CAM}.png') for d in folders]
        error = np.stack([im.astype('d') - gt for im in images], axis=2)
        active = sta & (dep > .5) & (dep < 80)
        for j, name in enumerate(CLASSES):
            mask = sta & ((sem == 8) == (j == 0))
            e = error[mask]
            if not len(e):
                continue
            rows.append(dict(raw=i, label=name, pixels=len(e), depth=int(active[mask].sum()),
                             mae=abs(e).mean((0, 2)).tolist(),
                             mse=np.square(e).mean((0, 2)).tolist(),
                             signed_rgb=e.mean(0).tolist()))
        y, x = np.where(active)
        rays = np.c_[x + .5, y + .5, np.ones(len(x))] @ np.linalg.inv(K).T
        xyz = (rays * dep[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
        sites.append(np.column_stack([np.repeat(i, len(x)), sem[y, x], xyz, gt[y, x],
                                      *(im[y, x] for im in images), x, y]))
    data = np.concatenate(sites)
    assert data.shape == (sum(r['depth'] for r in rows), 16)
    return rows, data


def retrieve(data):
    """One vote per train time. Replay the historical native nearest-pixel depth test."""
    raw, label = data[:, 0].astype(int), data[:, 1].astype(int)
    world = data[:, 2:5]
    counts = np.zeros((len(raw), 3), np.int32)
    sums = np.zeros((len(raw), 3, 3), np.float64)
    for i in TRAIN:
        pose, K, sta, sem, dep, rgb = load_view(i)
        tf = np.linalg.inv(pose)
        q = world @ tf[:3, :3].T + tf[:3, 3]
        z = q[:, 2]
        uv = (q @ K.T)[:, :2] / np.maximum(z[:, None], .1)
        x, y = np.floor(uv).astype(int).T
        idx = np.flatnonzero((z > .5) & (z < 80) & (x >= 0) & (x < 480) & (y >= 0) & (y < 320))
        x, y = x[idx], y[idx]
        d = dep[y, x]
        ok = sta[y, x] & (d > 0) & (abs(d - z[idx]) < .15 + .025 * z[idx])
        idx = idx[ok]
        colors = rgb[y[ok], x[ok]]
        same = sem[y[ok], x[ok]] == label[idx]
        far = abs(raw[idx] - i) > 10
        counts[idx, 0] += 1
        sums[idx, 0] += colors
        for j, flag in ((1, far), (2, same)):
            counts[idx[flag], j] += 1
            sums[idx[flag], j] += colors[flag]
    assert (counts[:, 1:] <= counts[:, :1]).all() and counts.max() <= len(TRAIN)
    return counts, sums / np.maximum(counts[:, :, None], 1)


def comparable(raw, errors):
    """Matched points for every reported column. Do not impute retrieval at zero support."""
    result = dict(n=len(raw), frames=int(len(np.unique(raw))))
    if not len(raw):
        return result
    mean = errors.mean(0)
    keys, ids = np.unique(raw, return_inverse=True)
    ids = ids.ravel()
    vals = np.stack([np.bincount(ids, weights=col) / np.bincount(ids)
                     for col in errors.T], axis=1)
    result.update(pooled=mean.tolist(), frame_mean=vals.mean(0).tolist())
    if errors.shape[1] == 3:
        result['retrieval_minus_fov_ci'] = h.m.interval(
            [dict(raw=int(v)) for v in keys], vals[:, 2] - vals[:, 0])
        result['retrieval_better_frames'] = (vals[:, 2:3] < vals[:, :2]).sum(0).tolist()
    return result


def describe(rows, data, counts, retrieved, name, frame):
    pool = [r for r in rows if r['label'] == name and (frame is None or r['raw'] == frame)]
    pixels = sum(r['pixels'] for r in pool)
    raw = data[:, 0].astype(int)
    select = (data[:, 1] == 8) == (name == 'vegetation')
    if frame is not None:
        select &= raw == frame
    raw = raw[select]
    hits, far, same = counts[select].T
    gt = data[select, 5:8]
    estimates = np.concatenate([data[select, 8:14].reshape(-1, 2, 3), retrieved[select]], axis=1)
    mae = abs(estimates - gt[:, None]).mean(2)
    n = len(hits)
    assert n == sum(r['depth'] for r in pool)
    domains = dict(zero=hits == 0, one_two=(hits > 0) & (hits < 3), three_plus=hits >= 3,
                   any_hit=hits > 0, no_far=far == 0, near_only=(hits > 0) & (far == 0),
                   any_far=far > 0, far_only=(far > 0) & (hits == far),
                   three_far=far >= 3, same_semantic=same > 0, three_same=same >= 3)
    assert sum(int(domains[k].sum()) for k in ('zero', 'one_two', 'three_plus')) == n
    split = {}
    for key, mask in domains.items():
        col = 3 if key in ('any_far', 'far_only', 'three_far') else (
            4 if key in ('same_semantic', 'three_same') else 2)
        use = key not in ('zero', 'no_far')
        if use:
            assert ((hits, far, same)[col - 2][mask] > 0).all()
        cols = [0, 1, col] if use else [0, 1]
        sub = comparable(raw[mask], mae[mask][:, cols])
        sub.update(fraction_of_depth=sub['n'] / n if n else None,
                   fraction_of_domain=sub['n'] / pixels)
        split[key] = sub
    dense = dict(pixels=pixels, frames=len(pool), depth_pixels=n, depth_fraction=n / pixels,
                 mae_by_frame=np.mean([r['mae'] for r in pool], axis=0).tolist())
    for k in ('mae', 'mse', 'signed_rgb'):
        dense[k] = np.average([r[k] for r in pool], weights=[r['pixels'] for r in pool], axis=0).tolist()
    return dict(domain=dense, depth=comparable(raw, mae[:, :2]), support=split)


def main(self_check):
    global h
    assert __debug__ and not Path('/dev/nvidia0').exists()
    assert len(HELD) == 20 and len(TRAIN) == 160 and set(HELD).isdisjoint(TRAIN)
    for name, digest in hp.PINS.items():
        assert hashlib.sha256((hp.AUDIT / name).read_bytes()).hexdigest() == digest, name
    sys.path.insert(0, str(hp.AUDIT))
    import history_probe as h
    assert h.HERE == hp.AUDIT
    hp.h = h
    old = h.D.parent / 'job/holdout/pred'
    new = old if self_check else h.W / HERE.name / 'road/job/holdout/pred'
    bindings = [hp.verify_images(old, True), hp.verify_images(new, False)]
    assert (bindings[0]['checkpoint'] == bindings[1]['checkpoint']) == self_check
    rows, data = collect([old, new])
    counts, colors = retrieve(data)
    groups = {k: {name: describe(rows, data, counts, colors, name, frame)
                  for name in CLASSES} for k, frame in [('early', None), ('raw004', 4), ('raw039', 39)]}
    digest = hashlib.sha256(np.column_stack([data[:, [0, 14, 15, 1]], counts]).astype('<i4').tobytes()).hexdigest()
    receipt = dict(sites=len(data), site_counts_sha256=digest, held=len(HELD), train=len(TRAIN),
                   source=h.sha(Path(__file__)), helper=h.sha(Path(hp.__file__)), self_check=self_check)
    if self_check:
        assert np.array_equal(data[:, 8:11], data[:, 11:14])
        assert all(r['mae'][0] == r['mae'][1] for r in rows)
    else:
        result = dict(**receipt, bindings=bindings, reference=hp.PINS, camera=CAM, groups=groups,
                      rows=rows, protocol=dict(
                          domain='Native 480x320, left held raw004..099. Valid instance 0 with semantic <10. Vegetation is class 8. Other static is the non-sky complement. Domain metrics do not require depth or successful retrieval.',
                          depth='Only 0.5<z<80 m at center. Backproject index+0.5 at the exposure pose. Training votes require old non-sky static domain and positive depth within 0.15+0.025z m at floor(uv). All 160 training times. Each vote has equal weight.',
                          columns='MAE vs held GT, RGB in [0,255]. [FOV, road] followed by training RGB mean error where defined. Pooled weights sites equally. frame_mean weights nonempty held frames equally. Domain MAE, MSE and signed RGB use pooled pixels. Signed is pred minus GT.',
                          support='zero, one_two, three_plus partition all center-depth sites. no_far includes zero. near_only, far_only exclude zero. any_far, far_only and three_far retrieve only abs(delta raw)>10. same_semantic and three_same retrieve only matching semantic IDs. Other supported subsets use all matching static observations.',
                          interval='Retrieval minus FOV on matched frame means, paired 10-raw blocks, 5000 draws. Null if fewer than four populated blocks. better_frames compares retrieval to FOV and road in that order.',
                          limits='Held depth localizes sites for diagnosis only. Matching is a proxy for potential supervision. A repeated pixel can represent the same surface. Quantization, foliage movement and occlusion affect this test.'))
        dest = HERE / 'records/vegetation.json'
        dest.parent.mkdir(exist_ok=True)
        h.save(dest, result)
        assert h.read(dest) == result
        receipt['sha256'] = h.sha(dest)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self', action='store_true')
    main(parser.parse_args().self)
