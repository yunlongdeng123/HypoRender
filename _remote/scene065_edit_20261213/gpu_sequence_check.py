"""Local protocol tests only. No real scene, CUDA, or model assets are read."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import gpu_queue
import gpu_sequence as seq
import recam_bridge


def fixture():
    roster = {name: dict(pose=np.eye(4).tolist(), dims=[1, 1, 1]) for name in ('ego', *seq.NAMES)}
    src = dict(anchor_raw=70, checkpoint=seq.SHA, roster=roster)
    rows = []
    for key in ('base', 'a9_1', 'a9_3', 'a9_5', 'both_5', 'delete_a9', 'delete_a3', 'a20_2',
                'a3_forward', 'a3_lateral', 'a3_joint', 'a3_yaw', 'ego_side', 'ego_yaw', 'ego_a9'):
        actors = {key[7:]: dict(active=False)} if key.startswith('delete_') else {}
        rows.append(dict(key=key, contacts=[1] if key == 'a9_5' else [],
                         request=dict(timestamp=0., actors=actors)))
    for case in ('E4', 'E5'):
        for i in range(121):
            rows.append(dict(key=f'{case}_{i:03d}', group=case, request=dict(timestamp=i/10), contacts=[]))
    return dict(source=src, records=rows, trajectory_sha='synthetic')


def synthetic(actors, color):
    # A9 occludes half of A20. Static fills the rest and the right side contains A3.
    z = np.zeros(seq.SHAPE, 'f')
    blank = np.zeros(seq.SHAPE+(3,), 'f')
    parts, remaining = {}, np.ones_like(z)
    tags = np.zeros_like(z, 'uint8')
    total = blank.copy()
    for i, (name, x) in enumerate([('a9', 1), ('a20', 3), ('a3', 7), ('static', 0)]):
        a = z.copy()
        if name == 'static':
            a[:] = 1.
        elif name in actors:
            a[1:5, x:x+4] = 1.
        v = a*remaining
        remaining -= v
        tags[v > 0] = seq.NAMES.get(name, 0)
        rgb = np.full_like(blank, (i+1)/8)
        rgb[..., 0] = color
        parts[name] = dict(premul=rgb*a[..., None], alpha=a, depth=a*(i+1),
                           visible=v, contribution=rgb*v[..., None])
        total += parts[name]['contribution']
    vis = {n: dict(active=n in actors, pixels=int((tags == t).sum())) for n, t in seq.NAMES.items()}
    image = np.rint(total*255).astype('uint8')
    return dict(visibility=vis, K=np.eye(3), T_map_camera=np.eye(4), owner=seq.ALIAS[tags],
                confidence=z, qwen_mask=z > 0, repair_mask=z > 0, prior_mask=z > 0,
                depth=1+z, alpha=1+z, parts=parts, rgb_linear=total, env=blank, environment=blank,
                static_rgb=parts['static']['premul'], other=blank, control=image, rgb=image,
                native_rgb=image, stats=dict(outside_support_changes=0))


class Fake:
    def __init__(self, backend):
        assert backend == 'gpu'
        b = SimpleNamespace(last_shadow=np.ones(1), K=np.eye(3), T=np.eye(4))
        self.cache = {k: (b,) for k in range(3)}
        self.road = {'timestamps': np.arange(20, 70)}

    def render(self, timestamp, cameras, appearance, layers, actors=None):
        assert appearance and (layers == (len(cameras) == 3 and seq.SHAPE == (320, 480)))
        active = {n: {} for n in seq.NAMES if n not in (actors or {})}
        views = {c: synthetic(active, timestamp/20) for c in cameras}
        return dict(timestamp=timestamp, checkpoint=seq.SHA, anchor_raw=70, views=views, actors=active)


def references(folder, plan):
    for camera in seq.CAMS:
        rows = []
        for r in plan['records']:
            if r['key'] not in seq.PROBE:
                continue
            args = r['request']
            active = set(seq.NAMES) - set(args.get('actors', {}))
            view = synthetic(active, args['timestamp']/20)
            path = folder/'cpu'/camera/(r['key']+'.npz')
            path.parent.mkdir(parents=True, exist_ok=True)
            tags = seq.geometry(view, active)['owner']
            np.savez_compressed(path, rgb=view['rgb'], alpha=view['alpha'], depth=view['depth'], owner=tags)
            rows.append(dict(key=r['key'], camera=camera, sha=seq.sha(path)))
        seq.save(folder/'cpu'/camera/'done.json', dict(binding={'plan.json': seq.PLAN}, rows=rows, restored=True))


def verify(folder):
    plan = fixture()
    times = {r['key']: r['request']['timestamp'] for r in plan['records']}
    references(folder, plan)
    runs = {}
    for name, mode in [('probe1', 'probe'), ('probe2', 'probe'),
                       ('engineering', 'engineering'), ('full', 'formal')]:
        out = folder/name
        # Keep the two cold probes at the actual export canvas. Downsize the
        # other 889 simulated views to exercise coverage without large files.
        shape = (320, 480) if mode == 'probe' else (8, 12)
        with patch.object(seq, 'SHAPE', shape), contextlib.redirect_stdout(io.StringIO()):
            seq.run(mode, out)
        meta = seq.read(out/'complete.json')
        action = 'formal_s1' if mode == 'formal' else mode
        runs[name] = gpu_queue.sequence(out, meta, action, times)
        if mode == 'probe':
            assert meta['restored'] and meta['a20_uncovered_pixels'] == 8 and meta['cpu_comparisons'] == 24
            for case, i in [('E4', 48), ('E5', 42)]:
                for cam in seq.CAMS:
                    recam_bridge.provenance(out, case, cam, i)
    assert runs['probe1']['digest'] == runs['probe2']['digest']
    assert runs['probe1']['layer_sha256'] == runs['probe2']['layer_sha256']
    assert runs['engineering']['e4_front'] == runs['full']['e4_front']
    assert runs['full']['frames'] == 768
    try:
        seq.run('probe', folder/'probe1')
    except FileExistsError:
        pass
    else:
        raise AssertionError('Existing output was reused')
    path = folder/'probe1/E4_048/front_candidate.png'
    path.write_bytes(b'corrupt synthetic test image')
    try:
        recam_bridge.provenance(folder/'probe1', 'E4', 'front', 48)
    except ValueError:
        pass
    else:
        raise AssertionError('Changed input accepted')
    assert 'torch' not in sys.modules
    return dict(synthetic=True, gpu_calls=0, repeat=True, rejected_existing=True, rejected_corrupt=True,
                full_size_probe_views=48, miniature_engineering_views=121, miniature_formal_views=768)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        seq.save(root/'plan.json', fixture())
        seq.save(root/'inputs.json', fixture()['source'])
        np.savez(root/'road.npz', timestamps=np.arange(20, 70))
        with patch.object(seq, 'ROOT', root), patch.object(gpu_queue, 'ROOT', root), \
                patch.object(seq, 'PLAN', seq.sha(root/'plan.json')), \
                patch.object(seq, 'ROAD', seq.sha(root/'road.npz')), \
                patch.dict(sys.modules, renderer=SimpleNamespace(Renderer=Fake)):
            print(json.dumps(verify(root)))
