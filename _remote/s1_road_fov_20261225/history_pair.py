"""Paired road RGB audit after 5K, CPU only. Recompute all historical masks from raw data.

In the remote _remote/s1_road_fov_20261225 checkout run with hyporender-cpu/bin/python -B.
--self reads FOV twice, checks the complete reference and emits only a stdout receipt.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  CUDA_VISIBLE_DEVICES='')
sys.dont_write_bytecode = True
import mechanism as mech
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent / 's1_side_audit_20261225'
PINS = {
    'history_probe.py': 'c89408f4de8561c67ef5a4e8d4cd2beb9e356d336975437149cc3af11e09be14',
    'panel.py': 'e5817c1595b41259b3b356f975cefc8cafb5bcb2077f9596310e873d80860651',
    'sampling.py': '74425456fdf7e60e6f71eb46a22d0bee6a37111cee120c41213da6ad30f4c27d',
    'records/history.json': 'b3eb62f23b53479729a5745bd300debfae197c63f068e536679f3a48b8fbbf7f',
    'records/road.json': '3bee64d96d9bea80b0a2ae3e5acff6d2fba75964363cb73ab95b5b9d77b50ddb',
    'records/panel.json': 'b9a071d2ad26fed74ffbf056206a24f8b5fda4fc8ec02c8e07d46ffcd9ecc63e',
}
SIDES = {2: 'left', 3: 'right'}
STRATA = ('no_confirmed', 'front_only', 'right_only', 'both')


def verify_images(folder, baseline):
    """Bind both routes to the physical held images, never the auxiliary FOV toggle."""
    manifest = folder.parent / 'manifest.json'
    book = h.read(manifest)
    assert book['step'] == 5000 and book['smoke'] is False and len(book['views']) == 117
    keys = {(i, c) for i in h.HELD for c in h.g.CAM.values()}
    table = {(r['raw'], r['camera']): r for r in book['views']}
    assert set(table) == keys and {p.name for p in folder.glob('*.png')} == {
        f'{i:03d}_{c}.png' for i, c in keys}
    if baseline:
        assert h.sha(manifest) == '4a28e809f18aa4824950fb49c74385d7166a74b81024f902ee136b1460a84d35'
    for (i, c), r in table.items():
        a = r['output']
        assert r['held'] and a['file'] == f'{i:03d}_{c}.png'
        assert h.sha(folder / a['file']) == a['sha256']
        K = np.array(h.g.V[i, c]['K'])
        np.testing.assert_allclose(r['tan'], [240 / K[0, 0], 160 / K[1, 1]], rtol=1e-6)
    return dict(manifest=h.sha(manifest), checkpoint=book['checkpoint'], count=len(table))


def held_candidates(i, cam, frame, xyz, cp, t, owner, vel):
    """Same mask as road_probe.py. Inference RGB never enters this rule."""
    v = h.g.V[i, h.g.CAM[cam.name]]
    lab, _, car, sem = h.masks(v)
    inst = h.g.support(v, 'instance')
    dep = np.load(io.BytesIO(h.g.check(v['depth'], v['input_sha256']['depth'])))['depth']
    u, x, y, _, _ = h.pre_mask(i, frame, cam, xyz, cp, t, vel)
    dyn = owner[u] != 0
    road = (sem == 0) & (h.g.support(v, 'valid') > 0)
    zvalid = (dep > .5) & (dep < 80)
    k = np.ones((5, 5), 'B')
    inner = cv2.erode(road.astype('B'), np.ones((11, 11), 'B'), borderType=0, borderValue=0)
    positive = cv2.dilate((zvalid & (sem == 0)).astype('B'), k)
    vehicle = np.zeros(lab.shape, 'B')
    vehicle[y[dyn], x[dyn]] = 1
    mask = (inner > 0) & np.isin(inst, h.actors) & (positive > 0) & (cv2.dilate(vehicle, k) == 0)
    assert not mask[y[dyn], x[dyn]].any() and not (mask & (car | (lab != 255))).any()
    return mask, dep


def collect(folders):
    frames, sites, details = [], [], []
    for i, frame in h.op.records(*h.op.SOURCES['065']):
        if i not in h.HELD:
            continue
        xyz, cp, _, t = h.g.returns(frame, False)
        owner, vel = h.g.moving(frame, xyz)
        for cam in frame.context.camera_calibrations:
            if cam.name not in SIDES:
                continue
            c = h.g.CAM[cam.name]
            v = h.g.V[i, c]
            mask, dep = held_candidates(i, cam, frame, xyz, cp, t, owner, vel)
            zone = cv2.resize(mask.astype('B'), (832, 555),
                              interpolation=cv2.INTER_NEAREST_EXACT)[38:518].astype(bool)
            images = [h.rgb(v)[:, :, ::-1]] + [h.png(d / f'{i:03d}_{c}.png') for d in folders]
            gt = h.canvas(images[0]).astype('d')
            mse = np.stack([np.square(h.canvas(im) - gt).mean(2) for im in images[1:]])
            part = np.stack([(mse * area).mean((1, 2)) for area in (zone, ~zone)])
            full = mse.mean((1, 2))
            np.testing.assert_allclose(part.sum(0), full, rtol=0, atol=1e-9)
            frames.append(dict(raw=i, view=SIDES[cam.name], area=float(zone.mean()),
                               selected=int(mask.sum()), candidate=part[0].tolist(),
                               rest=part[1].tolist(), total=full.tolist()))
            if cam.name != 3 or i < 100:
                continue
            if folders[0]!=folders[1]:details.append(mech.detail(i,mask,v,images,h,folders))
            y, x = np.where(mask & (dep > .5) & (dep < 80))
            T = np.asarray(v['T_source_world_from_camera'])
            rays = np.c_[x + .5, y + .5, np.ones(len(x))] @ np.linalg.inv(v['K']).T
            world = rays * dep[y, x, None] @ T[:3, :3].T + T[:3, 3]
            sites.append(np.column_stack([np.repeat(i, len(x)), x, y, world,
                                          *(im[y, x] for im in images)]))
    assert len(frames) == 78 and len({(r['raw'], r['view']) for r in frames}) == 78
    assert len(sites) == 19
    data = np.concatenate(sites)
    assert data.shape == (60819, 15)
    return frames, data, details


def pair(rows, values):
    values = np.asarray(values, dtype='d')
    delta = values[:, 1] - values[:, 0]
    return dict(mean=values.mean(0).tolist(), delta=float(delta.mean()),
                ci=h.m.interval(rows, delta), better=int((delta < 0).sum()),
                worse=int((delta > 0).sum()), equal=int((delta == 0).sum()))


def areas(frames, road, panel):
    result = {}
    for side in SIDES.values():
        for split in ('all', 'early', 'late'):
            rows = [r for r in frames if r['view'] == side and
                    (split == 'all' or (r['raw'] >= 100) == (split == 'late'))]
            assert len(rows) == {'all': 39, 'early': 20, 'late': 19}[split]
            out = dict(n=len(rows), selected=sum(r['selected'] for r in rows),
                       area=float(np.mean([r['area'] for r in rows])))
            for name in ('candidate', 'rest', 'total'):
                out[name] = pair(rows, [r[name] for r in rows])
            if split != 'early':
                prior = road['groups'][side + ('_held' if split == 'all' else '_held_late')]
                assert prior['selected'] == out['selected']
                np.testing.assert_allclose([out['area'], out['candidate']['mean'][0]],
                                           [prior['canvas_area'], prior['mse'][1]], rtol=0, atol=1e-9)
            if split == 'all':
                ref = panel['groups']['held_' + side]['fov']['total']
                assert abs(out['total']['mean'][0] - ref) < 1e-9
            result[side + '_' + split] = out
    return result


def observe(t, world, road):
    """Exactly 480 training images, with old masks and pre-existing LiDAR depths."""
    M = np.loadtxt(h.op.B / 'inputs/transform_matrix.txt')
    scale = np.linalg.norm(M[:3, 0])
    hits = np.zeros((len(t), 3), int)
    added = np.zeros_like(t)
    near=np.zeros_like(t)
    angle=np.zeros_like(t)
    ray=np.zeros_like(world)
    for k in np.unique(t):
        cam=h.g.V[int(k),h.g.CAM[3]]
        ray[t==k]=mech.norm(world[t==k]-np.array(cam['T_source_world_from_camera'])[:3,3])
    distant = np.zeros_like(t)
    old_rgb, new_rgb = np.zeros_like(world), np.zeros_like(world)
    total = 0
    for i in range(199):
        if i % 5 == 4:
            continue
        for key, tf, K, dep, valid, extra, image in h.views(i, road, M, scale):
            total += 1
            q = world @ tf[:3, :3].T + tf[:3, 3]
            z = q[:, 2]
            uv = (q @ K.T)[:, :2] / np.maximum(z[:, None], .1)
            x, y = np.floor(uv).astype(int).T
            j = np.flatnonzero((z > .5) & (z < 80) & (x >= 0) & (x < 480) & (y >= 0) & (y < 320))
            x, y = x[j], y[j]
            d = dep[y, x]
            match = (d > 0) & (abs(z[j] - d) < .15 + .025 * z[j])
            seen = match & valid[y, x]
            hits[j, key - 1] += seen
            old_rgb[j[seen]] += image[y[seen], x[seen]]
            new = match & extra[y, x]
            added[j] += new
            if key == 3:
                use = new & (abs(t[j] - i) > 10)
                near[j[new & ~use]]+=1
                dest=j[use]
                src=np.linalg.inv(tf)[:3,3]
                good=np.sum(mech.norm(world[dest]-src)*ray[dest],axis=1)<np.cos(np.deg2rad(1.))
                angle[dest[good]]+=1
                distant[j[use]] += 1
                new_rgb[j[use]] += image[y[use], x[use]]
    assert total == 480 and not hits[:, 1].any()
    return (hits, added, distant, near, angle, old_rgb / hits.sum(1).clip(min=1)[:, None],
            new_rgb / distant.clip(min=1)[:, None])


def analyze_sites(data, history, road):
    t = data[:, 0].astype(int)
    gt, fov, pred = data[:, 6:9], data[:, 9:12], data[:, 12:15]
    hits, added, distant, near, angle, old, new = observe(t, data[:, 3:6], road)
    code = (hits[:, 0] > 0).astype(int) + 2 * (hits[:, 2] > 0)
    metrics = np.column_stack([abs(rgb - gt).mean(1) for rgb in (fov, pred, old, new)])
    ref = history['groups']['all']
    assert ref['matched_by_cam'] == (hits > 0).sum(0).tolist()
    assert ref['new_three'] == int((added >= 3).sum())
    result = {}
    for idx, tag in enumerate((*STRATA, 'all')):
        mask = code == idx if tag != 'all' else np.ones(len(t), bool)
        anchor = ref if tag == 'all' else history['strata'][tag]
        pooled = metrics[mask, :2].mean(0)
        fov_mae = anchor['fov_mae_pooled' if tag == 'all' else 'fov_mae']
        assert int(mask.sum()) == anchor['n'] and abs(pooled[0] - fov_mae) < 1e-9
        rows, matched = [], []
        for i in sorted(set(t)):
            sel = mask & (t == i)
            if sel.any():
                rows.append(dict(raw=int(i), n=int(sel.sum()), mae=metrics[sel, :2].mean(0).tolist()))
            keep = sel & (distant >= 3)
            if keep.sum() >= 30:
                matched.append(dict(raw=int(i), n=int(keep.sum()), mae=metrics[keep].mean(0)))
        # The old color average is undefined for unconfirmed sites and the mixed 'all' pool.
        have_old = tag not in ('all', 'no_confirmed')
        columns = [0, 2, 3] if have_old else [0, 3]
        prev = (anchor['compare'] if have_old else
                history['groups']['all' if tag == 'all' else 'unconfirmed']['distant'])
        x = np.array([r['mae'] for r in matched])
        assert len(matched) == prev['n'] and sum(r['n'] for r in matched) == prev['sites']
        np.testing.assert_allclose(x[:, columns].mean(0), prev['mae'], rtol=0, atol=1e-8)
        np.testing.assert_allclose(h.m.interval(matched, x[:, columns[1]] - x[:, 0]),
                                   prev['ci'], rtol=0, atol=1e-8)
        weighted = np.array([r['n'] for r in rows])
        frame_values = np.array([r['mae'] for r in rows])
        np.testing.assert_allclose(np.average(frame_values, 0, weights=weighted), pooled, atol=1e-9)
        replay = dict(n=len(matched), sites=prev['sites'], pair=pair(matched, x[:, :2]),
                      old_training_mae=float(x[:, 2].mean()) if have_old else None,
                      distant_candidate_mae=float(x[:, 3].mean()))
        result[tag] = dict(sites=int(mask.sum()), frames=len(rows), pooled=pooled.tolist(),
                           pooled_delta=float(pooled[1] - pooled[0]), paired=pair(rows, frame_values),
                           distant_replay=replay, rows=rows)
    assert sum(result[tag]['sites'] for tag in STRATA) == len(data)
    digest = hashlib.sha256(np.column_stack([data[:, :3], code]).astype('<i4').tobytes()).hexdigest()
    return result, digest, mech.stratify(h,data,added,near,distant,angle)


def main(self_check):
    global h
    assert __debug__ and not Path('/dev/nvidia0').exists()
    for name, pin in PINS.items():
        assert hashlib.sha256((AUDIT / name).read_bytes()).hexdigest() == pin, name
    sys.path.insert(0, str(AUDIT))
    import history_probe as h
    assert h.HERE == AUDIT
    road, history, panel = [h.read(AUDIT / 'records' / (k + '.json')) for k in ('road', 'history', 'panel')]
    old = h.D.parent / 'job/holdout/pred'
    new = old if self_check else h.W / ROOT.name / 'road/job/holdout/pred'
    bindings = [verify_images(old, True), verify_images(new, False)]
    assert (bindings[0]['checkpoint'] == bindings[1]['checkpoint']) == self_check
    frames, data, details = collect([old, new])
    region = areas(frames, road, panel)
    sites, digest, extra = analyze_sites(data, history, road)
    receipt = dict(self_check=self_check, historical_summaries_verified=True,
                   site_raw_x_y_stratum_i32_sha256=digest, count=len(data),
                   frames=len(frames), training_views=480, source=h.sha(Path(__file__)))
    if self_check:
        assert np.array_equal(data[:, 9:12], data[:, 12:15])
        pairs = [v[k] for v in region.values() for k in ('candidate', 'rest', 'total')]
        pairs += [v[k] for tag in sites for v in (sites[tag], sites[tag]['distant_replay'])
                  for k in ('paired', 'pair') if k in v]
        assert all(v['delta'] == 0 and v['ci'] == [0., 0.] for v in pairs)
    else:
        report = dict(**receipt, bindings=bindings, extra=extra, alignment=mech.align_summary(details,h), mechanism=h.sha(ROOT/'mechanism.py'), reference=PINS, methods=['fov', 'road'],
                      strata=sites, regions=region, frame_records=frames,
                      protocol=dict(
                          sites='Right raw104..194 held pixels on candidate road with cached 0.5 < z < 80 m. Repeated surfaces possible. RGB MAE on native 480x320 in [0,255].',
                          strata='Old static mask plus depth within 0.15 + 0.025 z m in training. Front uses historical frame pose, sides use exposure poses. No left confirmations. Counts do not measure gradients.',
                          paired='Road minus FOV, equal weight to every nonempty held frame. Pooled uses equal site weights. Negative is lower error. CI is paired 95% bootstrap of 10-raw blocks, seed 65021, 5000 draws, for frame averages only.',
                          distant_replay='Historical comparator subset with at least 3 newly eligible right training depth matches with abs(delta raw)>10 and 30+ sites per held frame. Training color retrieval uses held depth for lookup only.',
                          regions='Both sides, early raw<100, late raw>=100. PIL bilinear 832x555 cropped rows [38,518). Nearest-exact labels. Each contribution divides by the entire canvas, including empty masks. Candidate plus rest equals total RGB MSE.'))
        dest = ROOT / 'records/history_pair.json'
        dest.parent.mkdir(exist_ok=True)
        h.save(dest, report)
        receipt['sha256'] = h.sha(dest)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self', action='store_true')
    main(parser.parse_args().self)
