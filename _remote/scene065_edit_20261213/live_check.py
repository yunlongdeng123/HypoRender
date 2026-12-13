"""Exercise live scene queries, with one CPU camera resident at any time."""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from capture import fingerprint
from renderer import Renderer
from scene import ROOT, CAMS, SHA, P0, REGISTRY, read, save, sha


# All dynamic calls are followed by a public-interface restore at timestamp zero.
# The repeated front request compares upper and lower case on the same exposure.
CASES = {
    'front_left': (('E5_042', True),),
    'front': (('a9_3', True), ('E4_048', True), ('delete_a3', False), ('a9_3', False)),
    'front_right': (('delete_a3', True), ('E5_042', False)),
}


def negative_tests(engine):
    invalid = {
        'unknown_alias': dict(actors={'a999': {}}),
        'numeric_owner': dict(actors={10: {}}),
        'duplicate_alias': dict(actors={'a9': {}, 'A9': {'active': False}}),
        'not_present': dict(actors={'A18': {'active': True}}),
        'no_visual_asset': dict(actors={'a0': {}}),
        'non_boolean': dict(actors={'a3': {'active': 1}}),
        'nonrigid': dict(actors={'A20': {'pose': np.diag([1., 2., 1., 1.])}}),
        'reflection': dict(ego_pose=np.diag([1., -1., 1., 1.])),
        'nonfinite_pose': dict(ego_pose=np.full((4, 4), np.nan)),
        'unknown_view': dict(cameras=['rear']),
        'duplicate_view': dict(cameras=['front', 'front']),
        'no_views': dict(cameras=[]),
        'negative_time': dict(timestamp=-.1),
        'nonfinite_time': dict(timestamp=float('nan')),
        'gpu_layers_on_cpu': dict(layers=True),
    }
    assert not REGISTRY['aliases']['a18']['in_world'] and REGISTRY['aliases']['a0']['in_world']
    rejected = []
    for label, override in invalid.items():
        req = dict(timestamp=0., cameras=['front'])
        req.update(override)
        try:
            engine.render(**req)
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError('invalid request accepted: '+label)
        assert not engine.cache, 'invalid request reached the renderer'
    return rejected


def check_owner(view, saved, actors):
    # Build the lookup directly from the alias registry, not renderer.ALIAS.
    labels = view['owner']
    assert labels.shape == (320, 480) and labels.dtype.kind == 'U'
    tags = {a:r['tag'] for a,r in REGISTRY['aliases'].items() if r['renderable']}
    visible = saved['alpha'] > .15
    assert set(view['visibility']) == set(tags)
    expected = np.full(labels.shape, 'background', dtype='<U10')
    expected[visible & (saved['owner'] == 0)] = 'static'
    for name, tag in tags.items():
        mask = saved['owner'] == tag
        if name not in actors:
            assert not mask.any(), name
        yy, xx = np.nonzero(mask & visible)
        bbox = None if not len(xx) else [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]
        assert view['visibility'][name] == dict(active=name in actors, pixels=len(xx), bbox=bbox), name
        expected[yy, xx] = name
    assert np.array_equal(labels, expected)
    assert not np.any(visible & (expected == 'background'))


def check_images(review, snapshot, key, camera, view):
    for stage, field in [('native','native_rgb'), ('candidate','rgb'), ('control','control')]:
        relative = f'media/{key}/{camera}_{stage}.png'
        path = review / relative
        assert sha(path) == snapshot['files'][relative]['sha'], relative
        saved = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert saved is not None and np.array_equal(saved[:, :, ::-1], view[field]), relative


def check_one(engine, camera, key, uppercase, request, roster, done, review, snapshot):
    args = dict(request, cameras=[camera])
    if uppercase:
        args['actors'] = {a.upper():state for a,state in request['actors'].items()}
    result = engine.render(**args)
    assert tuple(engine.cache) == (CAMS.index(camera),)
    assert tuple(result['views']) == (camera,)
    assert result['checkpoint'] == SHA and result['anchor_raw'] == 70
    assert result['timestamp'] == request['timestamp']
    actors = {}
    for name, state in roster.items():
        edit = request['actors'].get(name, {})
        if name != 'ego' and edit.get('active', True):
            actors[name] = dict(pose=edit.get('pose', state['pose']), dims=state['dims'])
    assert actors == result['actors']
    ego = request['ego_pose'] if request['ego_pose'] is not None else roster['ego']['pose']
    assert np.array_equal(result['ego_pose'], ego)
    view = result['views'][camera]
    assert np.array_equal(view['K'], done['K'])
    expected_T = np.asarray(ego) @ np.linalg.solve(roster['ego']['pose'], done['T'])
    np.testing.assert_allclose(view['T_map_camera'], expected_T, rtol=0., atol=1.e-8)
    path = ROOT/'cpu'/camera/(key+'.npz')
    row = next(m for m in done['rows'] if m['key'] == key)
    assert row['sha'] == sha(path)
    with np.load(path, allow_pickle=False) as data:
        saved = dict(data)
    for channel, value in saved.items():
        assert fingerprint(value) == row['hashes'][channel]
    for channel in ('rgb', 'depth', 'alpha'):
        current = view['native_rgb' if channel == 'rgb' else channel]
        assert current.dtype == saved[channel].dtype and np.array_equal(current, saved[channel]), (key,channel)
    check_owner(view, saved, actors)
    shadow = engine.cache[CAMS.index(camera)][0].last_shadow
    assert fingerprint(shadow) == row['shadow_sha'], (key, 'shadow')
    if key == 'base':
        # Compare the live restore with the original in-memory warmup and a
        # separately produced disk capture, including opacity and depth.
        warm = engine.cache[CAMS.index(camera)][1]
        assert all(np.array_equal(saved[n], warm[n]) for n in saved)
        assert np.array_equal(view['rgb'], saved['rgb'])
    if review is not None:
        check_images(review, snapshot, key, camera, view)
    return dict(camera=camera, key=key, uppercase=uppercase, native_sha256=row['sha'],
                rgb_sha256=fingerprint(view['rgb']), labels_sha256=fingerprint(view['owner']),
                pixels={n:view['visibility'][n]['pixels'] for n in P0},
                changed_pixels=int(np.any(view['rgb'] != view['native_rgb'], axis=2).sum()))


def main():
    if not __debug__:
        raise RuntimeError('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, help='report directory containing snapshots.json')
    review = parser.parse_args().review
    if review is not None and not review.is_absolute() and not (review/'snapshots.json').is_file():
        review = ROOT/review
    started = time.monotonic()
    cv2.setNumThreads(1)
    plan = read(ROOT/'plan.json')
    plan_sha = sha(ROOT/'plan.json')
    assert plan['source'] == read(ROOT/'inputs.json')
    requests = {r['key']:r['request'] for r in plan['records'] if r['probe']}
    snapshot = read(review/'snapshots.json') if review is not None else None
    if snapshot is not None:
        assert snapshot['checkpoint'] == SHA and snapshot['plan_sha'] == plan_sha
        assert snapshot['road_sha'] == sha(ROOT/'road.npz')
    engine = Renderer('cpu')
    rejected = negative_tests(engine)
    rows = []
    for camera in CAMS:
        done = read(ROOT/'cpu'/camera/'done.json')
        assert done['restored'] and done['binding']['plan.json'] == plan_sha
        for key, upper in (*CASES[camera], ('base', False)):
            row = check_one(engine, camera, key, upper, requests[key], plan['source']['roster'],
                            done, review, snapshot)
            rows.append(row)
            print(camera, key, row['pixels'], row['changed_pixels'], flush=True)
    pair = [r for r in rows if r['key'] == 'a9_3']
    assert len(pair) == 2 and dict(pair[0], uppercase=False) == pair[1]
    assert 'torch' not in sys.modules
    import resource
    proof = dict(passed=True, backend='cpu', anchor_raw=70, checkpoint=SHA,
                 plan_sha256=plan_sha, review_sha256=sha(review/'snapshots.json') if review else None,
                 sources={n:sha(ROOT/n) for n in ('scene.py','registry.json','renderer.py','cpu_backend.py',
                            'appearance.py','road_patch.py','ground.py','live_check.py')},
                 live_calls=len(rows), rows=rows, negative_requests=rejected, alias_replay_equal=True,
                 retained_cameras_max=1, restored=list(CAMS), owner_and_visibility_exact=True,
                 native_rgb_depth_alpha_shadow_exact=True,
                 report_images_verified=3*len(rows) if review else 0,
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 elapsed_s=time.monotonic()-started)
    save(ROOT/'live_check.json', proof)
    print('live CPU PASS', len(rows), 'calls', len(rejected), 'rejected', flush=True)


if __name__ == '__main__':
    main()
