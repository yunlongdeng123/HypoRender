"""CPU-only checks and construction of a strictly pre-raw070 road color reference."""
from pathlib import Path
import argparse
import hashlib
import json

import cv2
import numpy as np


def build_road(path, jobs=Path('/root/autodl-tmp/_wsjob')):
    """Each cell gets at most one vote per timestamp across both cameras.

    Use measured road returns exclusively. No detector, future masks or dense
    image propagation. Fit in source-world coordinates and store map coordinates.
    The geographic limits follow scene-065's earlier A3 attribution experiment.
    """
    path = Path(path)
    if path.exists() or path.suffix != '.npz':
        raise ValueError('use a fresh .npz output')
    cv2.setNumThreads(1)
    cfg = json.loads((jobs/'S1_front3_vehicle_box_only_20261210/config_C.json').read_bytes())
    catalog = Path(cfg['front3_views']).read_bytes()
    cameras = ['CAM_FRONT', 'CAM_FRONT_RIGHT']
    views = [v for v in json.loads(catalog)
             if v['camera'] in cameras and 20 <= v['raw'] < 70]
    if len({(v['camera'], v['raw']) for v in views}) != 100:
        raise ValueError('missing pre-anchor views')
    # Raw070 map_offset in streetworld_iteration_20261212/cpuanchor/extract.py.
    offset = np.array([-.07320941034027466, -.052908530124498504, .5287864887962024])
    x0, y0, step, nx, ny = 2308., 1353., .04, 600, 400
    points, colors, times = [], [], []
    digest = hashlib.sha256()
    for v in sorted(views, key=lambda s: (s['raw'], s['camera'])):
        T = np.asarray(v['T_source_world_from_camera'])
        valid = cv2.imread(v['valid'], cv2.IMREAD_GRAYSCALE)
        road = (np.load(v['semantic'], allow_pickle=False) == 0) & (valid > 0)
        core = cv2.erode(road.astype('uint8'), np.ones((5, 5), 'uint8'))
        with np.load(v['depth'], allow_pickle=False) as lidar:
            z = lidar['depth']
        y, x = np.where((z > .2) & (core != 0))
        rays = np.column_stack([x+.5, y+.5, np.ones(len(y))]) @ np.linalg.inv(v['K']).T
        p = (rays * z[y, x, None]) @ T[:3, :3].T + T[:3, 3]
        use = ((p[:, 0] >= x0) & (p[:, 0] < x0 + step*(nx-1)) &
               (p[:, 1] >= y0) & (p[:, 1] < y0 + step*(ny-1)) &
               (np.abs(p[:, 2]+20.8) < .45))
        if use.any():
            points.append(p[use])
            colors.append(cv2.imread(v['image'])[y[use], x[use], ::-1])
            times.append(np.full(use.sum(), v['raw'], np.int16))
            for a in [points[-1], colors[-1], times[-1]]:
                digest.update(a.tobytes())
    p, color, times = map(np.concatenate, (points, colors, times))

    def design(x, y):
        a, b = x-2320., y-1361.
        return np.stack([a, b, a*b, a*a, b*b, np.ones_like(a)], axis=-1)

    A = design(p[:, 0], p[:, 1])
    keep = np.ones(len(p), bool)
    for band in (.14, .1, .08, .07):
        if keep.sum() < 1000:
            raise ValueError('insufficient measured ground support')
        co = np.linalg.lstsq(A[keep], p[keep, 2], rcond=None)[0]
        keep = np.abs(p[:, 2]-A @ co) < band
    yy, xx = np.indices((ny, nx))
    height = design(x0+step*xx, y0+step*yy) @ co + offset[2]
    ix, iy = np.rint((p[keep, :2]-[x0, y0])/step).astype('i').T
    index = iy*nx+ix
    rows = np.unique(times[keep])
    total = np.zeros((ny, nx, 3), 'f')
    second = np.zeros_like(total)
    votes = np.zeros((ny, nx), np.int16)
    rgb = color[keep]
    frame = times[keep]
    for raw in rows:
        same = frame == raw
        def gather(value=None):
            counts = np.bincount(index[same], weights=value, minlength=nx*ny)
            block = counts.reshape(ny, nx).astype('f')
            # 12 cm radius per axis. Truncated kernel does not extrapolate unsupported cells.
            return cv2.GaussianBlur(block, (7, 7), 1.6, borderType=cv2.BORDER_CONSTANT)
        mass = gather()
        mean = np.stack([gather(a) for a in rgb[same].T], axis=-1) / np.maximum(mass[..., None], 1e-6)
        votes += (mass > 0)
        total += mean
        second += mean**2
    norm = np.maximum(votes[..., None], 1)
    rgb = total / norm
    spread = np.sqrt(np.maximum(0, second/norm-rgb**2).mean(axis=-1))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as out:
        np.savez(out, origin=np.array([x0, y0])+offset[:2], step=step,
                 height=height.astype('f'), rgb=rgb.astype('f'), votes=votes,
                 spread=spread.astype('f'), timestamps=rows)
    report = dict(source_views_sha256=hashlib.sha256(catalog).hexdigest(),
                  samples_sha256=digest.hexdigest(), cameras=cameras, window=[20, 69],
                  source_views=len(views), distinct_frames=len(rows), samples=len(p),
                  ground_returns=int(keep.sum()), cells=int(((votes >= 3) & (spread <= 14)).sum()),
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(json.dumps(report, allow_nan=False))
    return report


def self_test():
    """Deterministic CPU fixtures. No S1 or diffusion invocation is implied."""
    from appearance import A3, A9, A20, refine
    cv2.setNumThreads(1)
    K = np.array([[400., 0., 240.], [0., 400., 160.], [0., 0., 1.]])
    I = np.eye(4)

    def shift(x=0., z=0.):
        m = np.eye(4)
        m[0, 3], m[2, 3] = x, z
        return m

    def frame(value=80, z=20.):
        return dict(rgb=np.full((320, 480, 3), value, 'u1'),
                    depth=np.full((320, 480), z, 'f'), alpha=np.ones((320, 480), 'f'),
                    owner=np.zeros((320, 480), 'u1'))

    def car(im, rect, tag, z, color):
        im['owner'][rect] = tag
        im['depth'][rect] = z
        im['rgb'][rect] = color

    ref = np.empty((480, 832, 3), 'u1')
    y, x = np.indices((480, 832))
    ref[..., 0], ref[..., 1], ref[..., 2] = x//5, y//3, 91
    def call(s, t, change, removed=(), donor=None, delta=I, road=None, prior=ref):
        initial = [v.tobytes() for f in (s, t) for v in f.values()]
        result = refine(s, t, K, I, delta, change, removed, prior, donor, road)
        assert initial == [v.tobytes() for f in (s, t) for v in f.values()]
        assert result['confidence'].dtype == np.float32
        assert np.logical_and(result['confidence'] >= 0, result['confidence'] <= 1).all()
        assert not (result['repair_mask'] & result['prior_mask']).any()
        assert not (result['changed_mask'] & ~(result['body_mask'] | result['exposed_mask'])).any()
        assert result['stats']['outside_support_changes'] == 0
        json.dumps(result['stats'], allow_nan=False)
        return result

    src = frame()
    car(src, np.s_[120:200, 200:280], A9, 8., 70)
    assert not call(src, src, {})['changed_mask'].any()
    assert not call(src, src, {A9: I})['changed_mask'].any()

    # E2. A 2 m forward translation shrinks a planar car from 80 to 64 pixels.
    # Its former location can only expose the A9-absent surface.
    dst = frame()
    car(dst, np.s_[128:192, 208:272], A9, 10., 80)
    move = {A9: shift(z=2.)}
    donor = frame(132)
    r = call(src, dst, move, donor=donor)
    assert r['stats']['prior_pixels'] > 3500 and r['stats']['qwen_pixels'] > 1100
    assert r['rgb'][124, 240, 0] == 132 and r['control'][124, 240, 0] == 80
    assert (r['rgb'][160, 240] == np.rint(80+.85*(ref[240, 416].astype(float)-70))).all()
    assert np.all(r['rgb'][:110] == 80)
    bad = frame(220, z=9.)
    assert call(src, dst, move, donor=bad)['stats']['qwen_pixels'] == 0
    shadowed = frame(120)
    shadowed['native_rgb'] = np.full_like(dst['rgb'], 114)
    assert not call(src, dst, move, donor=shadowed)['repair_mask'].any()
    # Reject depth conflicts and uncovered bands of the official ReCam crop.
    invalid = frame()
    car(invalid, np.s_[120:200, 200:280], A9, 14., 50)
    assert not call(invalid, dst, move)['prior_mask'].any()
    upper = frame()
    car(upper, np.s_[2:18, 200:280], A9, 10., 100)
    assert not call(upper, upper, {A9: shift(x=.01)})['prior_mask'].any()

    # E4. A20 moves 0.8 m right at z=16, a shift of 20 px. The pickup's
    # original location may not donate body color to the new static road.
    lead = frame(110)
    car(lead, np.s_[136:184, 210:244], A20, 16., [170, 90, 70])
    queued = frame()
    car(queued, np.s_[136:184, 230:264], A20, 16., 60)
    lifted = call(src, queued, {A20: shift(x=.8)}, removed={A9}, donor=lead)
    assert np.array_equal(lifted['rgb'][160, 254], [170, 90, 70])
    assert np.array_equal(lifted['rgb'][160, 220], [80, 80, 80])
    assert not lifted['prior_mask'].any()
    assert not call(src, queued, {A20: shift(x=.8)}, {A9}, lead['rgb'])['repair_mask'].any()
    assert not call(src, queued, {A20: shift(x=.8)}, {A9})['changed_mask'].any()
    # Before A9 starts, a moving A20 may emerge beyond its right edge.
    stopped = frame()
    car(stopped, np.s_[120:200, 200:248], A9, 8., 70)
    emerging = {k: a.copy() for k, a in stopped.items()}
    car(emerging, np.s_[136:184, 248:264], A20, 16., 60)
    partial = call(stopped, emerging, {A20: shift(x=.8)}, donor=lead)
    assert np.array_equal(partial['rgb'][160, 254], [170, 90, 70])
    assert not partial['changed_mask'][emerging['owner'] != A20].any()
    # An independent retained object must stay untouched behind the removed car.
    behind = frame()
    car(behind, np.s_[140:180, 230:250], A3, 13., 40)
    protected = call(src, behind, {}, {A9}, lead)
    assert not protected['changed_mask'][behind['owner'] == A3].any()

    # E5. Simultaneously move camera and car. The A20 donor now shifts only 10 px.
    followed = frame()
    car(followed, np.s_[136:184, 220:254], A20, 16., 65)
    result = call(src, followed, {A20: shift(x=.8)}, {A9}, lead, shift(x=.4))
    assert np.array_equal(result['rgb'][160, 248], [170, 90, 70])
    assert not result['qwen_mask'][160, 215]
    assert not call(src, frame(), {}, {A9}, donor['rgb'], shift(x=.4))['repair_mask'].any()

    # E3. Road colors may only be used with independent measured support and
    # never at an explicitly shadowed or non-static receiving pixel.
    right = frame(70, 10.)
    car(right, np.s_[120:190, 200:280], A3, 6., 23)
    road_target = frame(24, 10.)
    atlas = dict(origin=np.array([-12., -8.]), step=.04,
                 height=np.full((400, 600), 10., 'f'), votes=np.full((400, 600), 5),
                 spread=np.zeros((400, 600), 'f'), rgb=np.full((400, 600, 3), 97., 'f'))
    road_target['shadow'] = np.zeros((320, 480), bool)
    road_target['shadow'][160:165, 240:245] = True
    neg = call(right, road_target, {}, {A3}, road=atlas)
    assert np.array_equal(neg['rgb'][140, 240], [97, 97, 97])
    assert np.array_equal(neg['rgb'][161, 241], [24, 24, 24])
    assert neg['stats']['dark_after'] < neg['stats']['dark_before']
    for key, value in [('votes', 2), ('spread', 16.), ('height', 14.)]:
        weak = dict(atlas)
        weak[key] = np.full_like(weak[key], value)
        assert not call(right, road_target, {}, {A3}, road=weak)['changed_mask'].any()
    assert not call(right, road_target, {}, {A3})['changed_mask'].any()

    # Missing roster updates or incompatible A9 donor geometry fail closed.
    for target, image in ((src, donor), (dst, src)):
        try:
            if target is src:
                call(src, target, {}, {A9}, image)
            else:
                call(src, target, move, donor=image)
            raise AssertionError('invalid geometry should have failed')
        except ValueError:
            pass
    replay = call(src, dst, move, donor=donor)
    assert all(np.array_equal(r[k], replay[k]) for k in r if k != 'stats')
    assert r['stats'] == replay['stats']
    print(json.dumps(dict(passed=True, kind='synthetic', rgb_shape=[320, 480, 3],
                          moving=r['stats'], pickup=lifted['stats'], road=neg['stats'],
                          native_restore=True, replay=True), allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build-road', type=Path)
    args = cli.parse_args()
    if args.build_road:
        build_road(args.build_road)
    else:
        self_test()
