"""Read-only diagnostics on the S1 integer-centre pixel lattice.

All ownership, poses and occlusion tests come from S1 and the simulation.
Image similarity and patch tracking are review signals only.
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from road_patch import _intersections
from scene import P0, NAMES


H, W = 320, 480
Y, X = np.indices((H, W), dtype='f')
U = (X+.5)*(832./480)-.5
V = (Y+.5)*(555./320)-.5-38.
VIDEO = (U >= 0) & (U < 831) & (V >= 0) & (V < 479)
ALL = np.ones((H, W), bool)
REGIONS = (*P0, 'road', 'context')


def check(test, why):
    if not test:
        raise ValueError(why)


def num(x):
    return round(float(x), 5)


def rm(a, xy):
    # OpenCV limits remap dimensions to signed 16-bit. Keep long lists in chunks.
    return np.concatenate([cv2.remap(a, part[:, None, :], None, cv2.INTER_LINEAR)[:, 0]
                           for part in np.array_split(xy.astype('f'), len(xy)//30000+1)])


def mae(x, y):
    return num(np.abs(x.astype('f')-y).mean())


def erode(mask):
    return cv2.erode(mask.astype('uint8'), np.ones((3, 3), 'uint8'),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def backproject(now, old, points, depth, name=None):
    """Map current centres to a past exposure using joint ego and object motion."""
    a, b = now['g'], old['g']
    tf = a['T_map_camera']
    if name in P0:
        tf = old['poses'][name] @ np.linalg.solve(now['poses'][name], tf)
    tf = np.linalg.solve(b['T_map_camera'], tf)
    rays = np.column_stack((points, np.ones(len(points)))) @ np.linalg.inv(a['K']).T
    xyz = (rays*depth[:, None]) @ tf[:3, :3].T + tf[:3, 3]
    p = xyz @ b['K'].T
    uv = p[:, :2]/np.maximum(.01, p[:, 2:])
    good = ((xyz[:, 2] > .2) & (uv[:, 0] >= 1) & (uv[:, 0] < W-2) &
            (uv[:, 1] >= 1) & (uv[:, 1] < H-2))
    return uv, xyz[:, 2], good


def road_mask(g, support, road):
    """Use a measured height field to distinguish ground from static background."""
    mask = np.zeros_like(support)
    y, x = np.where(support)
    if len(x):
        _, z, _, _, inside = _intersections(g['K'], g['T_map_camera'], road, x, y)
        mask[y, x] = inside & (abs(z-g['depth'][y, x]) < .45)
    return mask


def frame(g, poses, before, after, road, video):
    valid = VIDEO if video else ALL
    if video:
        check(before.shape == after.shape == (480, 832, 3), 'ReCam canvas')
        before, after = [cv2.remap(a, U, V, cv2.INTER_LINEAR) for a in (before, after)]
    check(before.shape == after.shape == (H, W, 3), 'S1 canvas')
    visible = (g['alpha'] > .55) & (g['depth'] > .2) & valid
    static = g['owner'] == 0
    exposed = static & valid & g['exposed_mask']
    ground = road_mask(g, exposed & visible, road)
    masks = {n: (g['owner'] == NAMES[n]) & valid for n in P0}
    masks.update(road=ground, context=static & valid & ~g['exposed_mask'] & ~g['repair_mask'])
    return dict(g=g, poses=poses, src=before, out=after, masks=masks, exposed=exposed,
                present=visible, valid=valid,
                gray={k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
                      for k, v in [('src', before), ('out', after)]})


def screen(now, name):
    mask = now['masks'][name]
    y, x = np.where(mask)
    out = dict(pixels=int(x.size))
    if name in P0:
        out['active'] = name in now['poses']
        if name in now['poses']:
            g = now['g']
            c = np.linalg.solve(g['T_map_camera'], now['poses'][name])[:3, 3]
            if c[2] > .2:
                out['projected_center'] = (g['K'] @ c / c[2])[:2].round(3).tolist()
    if x.size:
        if name in P0:
            out.update(visible_center=[num(x.mean()), num(y.mean())],
                       xyxy=[int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)])
        out['rgb_delta'] = mae(now['out'][mask], now['src'][mask])
        if name == 'road':
            for side in ('src', 'out'):
                out[side+'_dark'] = int((now['gray'][side][mask] < 40).sum())
    return out


def old_body(now, base):
    """Test whether vacated road colours move closer to an old vehicle image."""
    y, x = np.where(now['masks']['road'])
    if not x.size:
        return {}
    u, z, good = backproject(now, base, np.column_stack((x, y)), now['g']['depth'][y, x])
    if not good.any():
        return {}
    u, z, x, y = u[good], z[good], x[good], y[good]
    ix, iy = np.rint(u).astype(int).T
    old = rm(base['src'], u).astype('f')
    d1 = np.abs(now['src'][y, x]-old).mean(1)
    d2 = np.abs(now['out'][y, x]-old).mean(1)
    values = {}
    for n in P0:
        mask = erode(base['masks'][n] & base['present'])[iy, ix]
        mask &= (base['g']['depth'][iy, ix] < z-.2) & (d1 >= 20.)
        if mask.any():
            near = mask & (d2 < 20.) & (d1-d2 >= 10.)
            values[n] = dict(eligible=int(mask.sum()), closer=int(near.sum()),
                             rate=num(near.sum()/mask.sum()))
    return values


def track(now, prev, support, uv, xy):
    """Forward/backward-checked patch displacements at common source corners."""
    if len(xy) < 32:
        return {}
    corners = cv2.goodFeaturesToTrack(now['gray']['src'], 60, .01, 4, mask=support.astype('uint8'))
    if corners is None or len(corners) < 3:
        return {}
    idx = np.zeros((H, W), int)
    idx[xy[:, 1], xy[:, 0]] = np.arange(len(xy))
    x, y = np.rint(corners[:, 0]).astype(int).T
    expected = uv[idx[y, x]] - corners[:, 0]
    good = np.ones(len(x), bool)
    vectors = {}
    for side in ('src', 'out'):
        a, b = now['gray'][side], prev['gray'][side]
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None, winSize=(13,13), maxLevel=2)
        p, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(13,13), maxLevel=2)
        good &= (ok[:, 0] > 0) & (back[:, 0] > 0)
        good &= np.linalg.norm(p[:, 0]-corners[:, 0], axis=1) < 1.
        good &= (q[:, 0] >= 0).all(1) & (q[:, 0] < [W-1, H-1]).all(1)
        vectors[side] = q[:, 0]-corners[:, 0]
    result = dict(corners=len(x), matched=int(good.sum()))
    if good.sum() >= 3:
        def length(v):
            return num(np.median(np.linalg.norm(v[good], axis=1)))
        result['predicted_px'] = length(expected)
        for side, vec in vectors.items():
            result[side+'_px'] = length(vec)
            result[side+'_error_px'] = length(vec-expected)
    return result


def temporal(now, prev, name):
    mask = erode(now['masks'][name] & now['present'])
    old = erode(prev['masks'][name] & prev['present'])
    if name == 'context':
        # Stratified grid background control at 1/25 density.
        mask &= (X % 5 == 2) & (Y % 5 == 2)
    y, x = np.where(mask)
    if len(x) == 0 or not old.any():
        return {}
    xy = np.column_stack((x, y))
    uv, z, ok = backproject(now, prev, xy, now['g']['depth'][y, x], name)
    if not ok.any():
        return {}
    uv, z, xy = uv[ok], z[ok], xy[ok]
    ix, iy = np.rint(uv).astype(int).T
    ok = old[iy, ix] & (abs(rm(prev['g']['depth'], uv)-z) < .15+.045*z)
    if not ok.any():
        return {}
    uv, xy = uv[ok], xy[ok]
    x, y = xy.T
    result = dict(support=len(x), predicted_median_px=num(np.median(np.linalg.norm(uv-xy, axis=1))))
    for side in ('src', 'out'):
        result[side+'_mae'] = mae(now[side][y, x], rm(prev[side], uv))
    result['excess'] = num(result['out_mae']-result['src_mae'])
    if name in P0:
        support = np.zeros_like(mask)
        support[y, x] = True
        result['tracks'] = track(now, prev, support, uv, xy)
    return result


def measure(key, camera, now, base, prev=None):
    row = dict(key=key, camera=camera, exposed_static=int(now['exposed'].sum()),
               road_old_rgb=old_body(now, base), regions={})
    for name in REGIONS:
        result = screen(now, name)
        if prev is not None:
            result['temporal'] = temporal(now, prev, name)
        row['regions'][name] = result
    if prev is not None:
        for side in ('src', 'out'):
            row[side+'_step_mae'] = mae(now[side][now['valid']], prev[side][now['valid']])
    return row


def pct(values, p):
    return None if not values else num(np.percentile(values, p))


def summarize(rows):
    """Rank observations for inspection. Thresholds do not certify perceptual quality."""
    check(len(rows) == 121 and [r['key'][-3:] for r in rows] == [f'{i:03d}' for i in range(121)],
          'Incomplete 10 Hz sequence')
    result, events, ranked = {}, [], []
    for name in REGIONS:
        count = [r['regions'][name]['pixels'] for r in rows]
        valid = [(r['key'], r['regions'][name].get('temporal', {})) for r in rows[1:]]
        valid = [(k, d) for k, d in valid if d.get('support', 0) >= 32]
        diffs = [d['excess'] for _, d in valid]
        threshold = None
        if len(diffs) >= 8:
            center = np.median(diffs)
            threshold = num(max(5., center+4.5*1.4826*np.median(abs(np.asarray(diffs)-center))))
        errors = []
        for key, d in valid:
            if threshold is not None and d['excess'] > threshold:
                events.append(dict(key=key, region=name, signal='temporal_excess', value=d['excess']))
            t = d.get('tracks', {})
            if t.get('matched', 0) >= 3:
                errors.append(t['out_error_px']-t['src_error_px'])
                if t['predicted_px'] >= 1 and t['src_px'] >= .75 and t['out_px'] < .25:
                    events.append(dict(key=key, region=name, signal='slow_patch', value=t['out_px']))
        result[name] = dict(visible_frames=sum(n>0 for n in count), peak_pixels=max(count),
                            valid_transitions=len(valid), excess_median=pct(diffs, 50),
                            excess_p95=pct(diffs, 95), screening_threshold=threshold,
                            src_p95=pct([d['src_mae'] for _, d in valid], 95),
                            out_p95=pct([d['out_mae'] for _, d in valid], 95),
                            tracked_pairs=len(errors), added_track_error_p95_px=pct(errors, 95))
        if valid:
            key, d = max(valid, key=lambda item:item[1]['excess'])
            ranked.append(dict(key=key, region=name, signal='peak_excess', value=d['excess']))
    duplicate, still = [], []
    for r in rows[1:]:
        if r['repeat_input']:
            still.append(r['out_step_mae'])
        elif r['repeat_output']:
            duplicate.append(r['key'])
        for name, d in r['road_old_rgb'].items():
            if d['eligible'] >= 32 and d['rate'] >= .1:
                events.append(dict(key=r['key'], region=name, signal='old_rgb', value=d['rate']))
    road = [r['regions']['road'] for r in rows]
    road_count = sum(x['pixels'] for x in road)
    dark = {side: sum(x.get(side+'_dark', 0) for x in road) for side in ['src', 'out']}
    peaks = sorted(ranked, key=lambda v:-v['value'])
    use = list(dict.fromkeys(duplicate + [v['key'] for v in peaks[:2]] +
                              [v['key'] for v in events if v['signal'] != 'temporal_excess']))[:3]
    return dict(regions=result, unchanged_input_pairs=len(still), still_output_mae_p95=pct(still, 95),
                changed_input_repeat_output=duplicate, road_observations=road_count, dark_pixels=dark,
                events=events, peaks=peaks, picks=use)
