"""Check raw070 metric edits against captured owners and an independent camera table.

No renderer is invoked. Test rig transport using absolute world poses. Test image
evidence separately on the CPU-rendered frontmost owner maps. Projected physical
boxes are coarse support envelopes, not exact silhouettes or visibility labels.
"""
from itertools import combinations, product
import cv2
import numpy as np

import gpu_backend as gpu
from scene import ROOT, CAMS, NAMES, P0, SHA, World, read, save, sha


SIGN = np.asarray(list(product((-1., 1.), repeat=3)))
EDGES = [(i, j) for i, j in combinations(range(8), 2) if (i ^ j) in (1, 2, 4)]
W, H = 480, 320


def maximum(a):
    return float(np.abs(a).max())


def project_box(K, camera, state):
    """Clip all 12 box edges at the same optical near plane as the rasterizer."""
    rel = np.linalg.solve(camera, np.asarray(state['pose'], float))
    center = rel[:3, 3]
    xyz = (SIGN * (.5*np.asarray(state['dims']))) @ rel[:3, :3].T + center
    points = list(xyz[xyz[:, 2] >= .2])
    for i, j in EDGES:
        a, b = xyz[i], xyz[j]
        if (a[2] < .2) != (b[2] < .2):
            points.append(a + (b-a)*((.2-a[2])/(b[2]-a[2])))
    if len(points) < 3:
        return None, None
    uv = np.asarray(points) @ K.T
    hull = cv2.convexHull((uv[:, :2]/uv[:, 2:]).astype('f'))
    c = K @ center
    return hull, (c[:2]/c[2] if c[2] >= .2 else None)


def observed(owner, tag, hull, center):
    y, x = np.nonzero(owner == tag)
    row = dict(pixels=int(x.size))
    if center is not None:
        row['box_center_px'] = center.round(3).tolist()
    if hull is not None:
        image = np.array([[-.5,-.5],[W-.5,-.5],[W-.5,H-.5],[-.5,H-.5]], 'f')
        area, _ = cv2.intersectConvexConvex(image, hull)
        row['box_in_frame_px2'] = round(max(0., float(area)), 2)
    if x.size:
        row['visible_center_px'] = [round(float(x.mean()), 3), round(float(y.mean()), 3)]
        row['visible_xyxy'] = [int(x.min()),int(y.min()),int(x.max()),int(y.max())]
        if hull is None:
            row['outside_2px'] = row['pixels']
        else:
            # Test only owner pixels. Missing pixels inside the envelope can be
            # other surfaces, windows, occlusions, or a clipped field of view.
            outside = np.array([-cv2.pointPolygonTest(hull, (float(u), float(v)), True)
                                for u, v in zip(x, y)])
            row['outside_2px'] = int((outside > 2).sum())
            row['outside_p95_px'] = round(max(0., float(np.percentile(outside, 95))), 3)
    return row


def delta_px(cur, base, field):
    if field not in cur or field not in base:
        return None
    return (np.asarray(cur[field]) - base[field]).round(3).tolist()


def relative_transforms(cameras):
    return [np.linalg.solve(cameras[1], cam) for cam in cameras]


def axis_gap(a, b):
    """Independent planar support test for the upright A9 and A20 boxes."""
    ta, tb = [np.asarray(s['pose']) for s in (a, b)]
    axes = np.column_stack((ta[:2, :2], tb[:2, :2]))
    pa = np.abs(axes.T @ ta[:2, :2]) @ (np.asarray(a['dims'])[:2]/2.)
    pb = np.abs(axes.T @ tb[:2, :2]) @ (np.asarray(b['dims'])[:2]/2.)
    gap = np.abs(axes.T @ (ta[:2, 3]-tb[:2, 3])) - pa - pb
    gap_z = abs(ta[2, 3]-tb[2, 3]) - (a['dims'][2]+b['dims'][2])/2
    return float(max(gap.max(), gap_z))


def main():
    if not __debug__:
        raise RuntimeError('enable assertions')
    cv2.setNumThreads(1)
    src = read(ROOT/'inputs.json')
    plan = read(ROOT/'plan.json')
    assert plan['source'] == src and src['checkpoint'] == SHA == gpu.SHA
    assert src['anchor_raw'] == gpu.RAW == 70
    assert [(src['roster'][name]['tag'],src['roster'][name]['object_id']) for name in P0] == [
        (10,10), (21,24), (4,4)]
    frames = [r for r in plan['records'] if r['probe']]
    keys = [r['key'] for r in frames]
    assert keys[0] == 'base' and len(keys) == len(set(keys))
    world = World(src)
    _, _, physical = gpu.metadata()
    assert tuple(row['camera'] for row in physical) == tuple('CAM_'+c.upper() for c in CAMS)
    plan_sha = sha(ROOT/'plan.json')
    report = dict(checkpoint=SHA, plan_sha256=plan_sha, anchor_raw=70,
                  queries=len(frames), camera_queries=3*len(frames),
                  calibration={}, rig={}, cases={}, review=[], owner_summary={})
    expected, actual, intrinsics, receipts = [], [], [], {}
    for c, meta in zip(CAMS, physical):
        folder = ROOT/'cpu'/c
        done = read(folder/'done.json')
        assert done['restored'] and done['binding'] == read(folder/'binding.json')
        assert done['binding']['plan.json'] == plan_sha
        assert [r['key'] for r in done['rows']] == keys
        receipts[c] = {r['key']: r for r in done['rows']}
        K, T = gpu.calibration(meta)
        k, t = np.array(done['K']), np.array(done['T'])
        assert k.shape == (3,3) and t.shape == (4,4)
        dt = float(np.linalg.norm(t[:3,3]-T[:3,3]))
        dk, dr = maximum(k-K), maximum(t[:3,:3]-T[:3,:3])
        report['calibration'][c] = dict(K_max_px=dk, T_translation_m=dt,
                                        T_rotation_max=dr, model_time=meta['model_timestamp'])
        assert dk < 1e-4 and dt < .001 and dr < 2e-6, (c, dk, dt, dr)
        expected.append(T)
        actual.append(t)
        intrinsics.append(K)
    origins = relative_transforms(actual)
    restore = {c: {} for c in CAMS}
    rig_error = transform_error = 0.
    pressure = []
    for rec in frames:
        key, req = rec['key'], rec['request']
        # Build absolute poses without using the compiler or any render output.
        roster = {name: dict(v) for name,v in src['roster'].items()}
        if req['ego_pose'] is not None:
            roster['ego']['pose'] = req['ego_pose']
        for name, spec in req['actors'].items():
            if not spec.get('active',True):
                del roster[name]
            elif 'pose' in spec:
                roster[name]['pose'] = spec['pose']
        q = world.compile(**req)
        assert roster == q['roster'] and tuple(q['cameras']) == CAMS
        absent = {NAMES[name] for name in src['roster'].keys()-roster.keys()}
        assert q['removed'] == absent
        for name, v in roster.items():
            movement = q['delta'] if name == 'ego' else q['motions'].get(v['tag'], np.eye(4))
            transform_error = max(transform_error, maximum(movement @ src['roster'][name]['pose'] - v['pose']))
        reference = [np.asarray(roster['ego']['pose']) @ np.linalg.solve(src['roster']['ego']['pose'], T)
                     for T in expected]
        projected_rig = [q['delta'] @ T for T in actual]
        for rel, prior in zip(relative_transforms(projected_rig), origins):
            rig_error = max(rig_error, maximum(rel-prior))
        for cpu, ref in zip(projected_rig, reference):
            assert np.linalg.norm(cpu[:3,3]-ref[:3,3]) < .001 and maximum(cpu[:3,:3]-ref[:3,:3]) < 3e-6
        gap = None
        if {'a9','a20'} <= roster.keys():
            gap = axis_gap(roster['a9'], roster['a20'])
            assert abs(gap-rec['gap_m']) < 1e-5
            if gap < 0:
                pressure.append(key)
        case = dict(group=rec['group'], t=req['timestamp'], gap_m=rec['gap_m'],
                    contacts=rec['contacts'], views={})
        report['cases'][key] = case
        for c, K, T in zip(CAMS, intrinsics, reference):
            folder = ROOT/'cpu'/c
            meta = read(folder/(key+'.json'))
            assert meta == receipts[c][key] and meta['camera'] == c
            p = folder/(key+'.npz')
            assert sha(p) == meta['sha']
            with np.load(p, allow_pickle=False) as d:
                owner = d['owner']
            assert owner.shape == (H,W) and owner.dtype == np.uint8
            assert set(map(int,np.unique(owner))) <= {v['tag'] for v in roster.values()}
            view = dict(actors={})
            case['views'][c] = view
            if key == 'base':
                restore[c] = owner
            base = restore[c]
            # A fixed rig can reveal unrelated owners behind a changed vehicle.
            # Count those transitions separately from changes between untouched labels.
            if np.array_equal(q['delta'],np.eye(4)):
                tags = list(absent | q['motions'].keys())
                touched = np.isin(base,tags) | np.isin(owner,tags)
                view['other_label_swaps'] = int(((base != owner) & ~touched).sum())
                view['newly_exposed'] = int((np.isin(base,tags) & ~np.isin(owner,tags)).sum())
            for name in P0:
                tag = NAMES[name]
                if name not in roster:
                    assert not (owner == tag).any() and meta['owner_pixels'][name] == 0
                    view['actors'][name] = dict(pixels=0, removed=True)
                    continue
                item = observed(owner, tag, *project_box(K, T, roster[name]))
                assert item['pixels'] == meta['owner_pixels'][name]
                view['actors'][name] = item
                if item['pixels'] and item['outside_2px'] > .05*item['pixels']:
                    report['review'].append([key,c,name,item['outside_2px'],item['pixels']])
                if key != 'base' and (name in req['actors'] or req['ego_pose'] is not None):
                    orig = report['cases']['base']['views'][c]['actors'][name]
                    for field, label in [('box_center_px','box_delta_px'),('visible_center_px','visible_delta_px')]:
                        change = delta_px(item, orig, field)
                        if change is not None:
                            item[label] = change
    assert rig_error < 1e-8 and transform_error < 1e-8
    report['rig'] = dict(relative_transform_max=rig_error, absolute_pose_max=transform_error)
    report['a9_a20_intersections'] = pressure
    for name in P0:
        items = [view['actors'][name] for case in report['cases'].values() for view in case['views'].values()]
        visible = [a for a in items if a['pixels']]
        report['owner_summary'][name] = dict(visible_views=len(visible),
            pixels=sum(a['pixels'] for a in visible), outside_2px=sum(a['outside_2px'] for a in visible))
    report['note'] = ('Rig checks compare rigid transform algebra with physical calibration. '
        'Visible centroid shifts include occlusion. The 2 px hull margin and >5% review flag '
        'are diagnostics, not silhouette ground truth. Pressure cases are not feasible trajectories.')
    report['integrity_passed'] = True
    save(ROOT/'geometry.json', report)
    print('views', report['camera_queries'], 'rig', report['rig'], 'owners', report['owner_summary'],
          'A9/A20 intersections',pressure,'review',len(report['review']))


if __name__ == '__main__':
    main()
