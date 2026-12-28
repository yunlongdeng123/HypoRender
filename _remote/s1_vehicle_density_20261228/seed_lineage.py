"""Scene 065. Reconstruct seed scales on CPU and read surviving split ancestry.

CUDA_VISIBLE_DEVICES='' /root/autodl-tmp/envs/drivingeditor/bin/python -Bu seed_lineage.py
For a second checkpoint with the same ordered seeds, use --checkpoint FILE --out OTHER.json.
Only run on trusted full-state files on the training server. No GPU or optimizer updates.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.spatial import cKDTree
import torch

HERE = Path(__file__).resolve().parent
J = Path('/root/autodl-tmp/_wsjob/s1_h35_20261227/coord')
D = J / 'D/runtime'
BASE = J / 'trials/z1/job/formal_R/complete_002000.pt'
MIN_D2 = 1.e-7
DIGESTS = {}


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(p):
    DIGESTS[str(p.relative_to(J))] = digest(p)
    return p


def read(p):
    return json.loads(bind(p).read_bytes())


def read_cloud(p):
    with bind(p).open('rb') as f:
        assert f.readline().strip() == b'ply'
        assert f.readline().strip() == b'format binary_little_endian 1.0'
        n = int(f.readline().split()[-1])
        for field in 'x y z nx ny nz red green blue time'.split():
            kind = 'uchar' if field in ('red', 'green', 'blue') else 'float'
            assert f.readline().strip().decode() == f'property {kind} {field}'
        assert f.readline().strip() == b'end_header'
        a = np.fromfile(f, dtype=[('xyz', '<f4', (3,)), ('normal', '<f4', (3,)),
                                  ('rgb', 'u1', (3,)), ('time', '<f4')])
        assert len(a) == n and n
    return a


def knn(points, scale):
    assert len(points) >= 4
    dist, idx = cKDTree(points).query(points, k=4, workers=2)
    assert np.all(dist[:, 0] == 0)
    # The same zero distance is removed when duplicate positions tie with self.
    d2 = np.mean(dist[:, 1:] ** 2, axis=1)
    return np.sqrt(np.maximum(d2, MIN_D2)) / scale, idx[:, 1:]


def q(m):
    return np.round(100 * np.percentile(m, [25, 50, 75, 95]), 5).tolist()


def n(mask):
    return int(np.count_nonzero(mask))


def init():
    cfg = read(D / 'config_C.json')
    assert cfg['dynamic_random_init_point'] == 0 and cfg['contract']
    assert Path(cfg['source_path']) == D / 'inputs'
    roster = read(Path(cfg['editable_root']) / 'actor_roster.json')
    src = Path(cfg['editable_observations']) / 'observations'
    obs = [{b['track']: b for b in read(src / f'{r:03d}.json')['boxes']} for r in range(199)]
    T = np.loadtxt(bind(D / 'inputs/transform_matrix.txt'))
    scale = np.linalg.norm(T[:3, 0])
    assert abs(np.linalg.det(T[:3, :3] / scale) - 1) < 1.e-6
    files = sorted((D / 'inputs').glob('points3d_dynamic_*.ply'))
    tags = [int(p.stem.rsplit('_', 1)[1]) for p in files]
    assert tags == cfg['dynamic_actor_ids']
    clouds = [read_cloud(p) for p in files]
    tag = np.repeat(tags, [len(a) for a in clouds])
    data = np.concatenate(clouds)
    xyz = (data['xyz'].astype(float) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
    stamp = data['normal'][:, 0].copy()
    raw = np.rint((stamp + 1.98) / .02).astype(int).clip(0, 198)
    pooled, idx = knn(xyz, scale)
    mixed = (tag[idx] != tag[:, None]).any(1)
    body = np.empty_like(pooled)
    no_mix = np.empty_like(pooled)
    for i in tags:
        s = tag == i
        track = roster[str(i)]
        points = xyz[s]
        no_mix[s], _ = knn(points, scale)
        frames = raw[s]
        local = np.empty_like(points)
        dims = []
        for r, row in enumerate(obs):
            k = frames == r
            if track not in row:
                assert not k.any(), (r, i)
                continue
            obj = row[track]
            dims.append(obj['dimensions'])
            M = T @ np.asarray(obj['world_from_actor']).reshape(4, 4)
            R = M[:3, :3] / scale
            assert abs(R.T @ R - np.eye(3)).max() < 1.e-5
            local[k] = (points[k] - M[:3, 3]) @ R
        limit = (np.median(dims, 0) / 2 + cfg['editable_init_box_margin_m']) * scale
        body[s], _ = knn(np.clip(local, -limit, limit), scale)
    return tag, stamp, pooled, mixed, no_mix, body, scale, cfg


def load_state(p):
    receipt = Path(str(p) + '.json')
    expected = json.loads(receipt.read_bytes())
    assert p.stat().st_size == expected['bytes'] and digest(p) == expected['sha256']
    with p.open('rb') as f:
        compressed = f.read(2) == b'\x1f\x8b'
    with (gzip.open if compressed else open)(p, 'rb') as f:
        d = torch.load(f, map_location='cpu', weights_only=False)
    assert d['schema'] == 'scratch_layers.complete.v1' and d['step'] == expected['step']
    assert d['runtime']['dynamic']['no_time_split'] and not d['runtime']['dynamic']['t_grad']
    v = d['dynamic']
    assert all(g['lr'] == 0 for g in v[14]['param_groups'] if g['name'] == 't')
    assert sum(g['name'] == 't' for g in v[14]['param_groups']) == 1
    for k in ['engine/scene/gaussian_model.py', 'engine/scene/waymo_loader2.py',
              'engine/scene/hybrid_sgcm_helpers.py', 'base_code/editable_models.py',
              'base_code/train_pair.py', 'base_code/confidence.py', 'code/models.py']:
        assert digest(bind(D / k)) == d['source_sha256'][k]
    return d, expected['sha256'], digest(receipt)

def run(p):
    seed, t0, world, mixed, separate, local, scale, cfg = init()
    d, ck, receipt = load_state(p)
    v = d['dynamic']
    tag = v[18].numpy().ravel()
    uid = d['unique_rows']['dynamic']['uid'].numpy().ravel()
    line = v[14]['sgcm_lineage_v1']['lineage_ids'].numpy().ravel()
    birth = d['local']['dynamic']['birth'].numpy().ravel()
    stamp = v[7].detach().numpy().ravel()
    assert len(np.unique(uid)) == len(uid)
    assert line.min() >= 0 and line.max() < len(seed) and (seed[line] == tag).all()
    assert np.all(np.isfinite(stamp)) and np.all(np.isfinite(t0))
    original = birth == 0
    assert (original == (uid < len(seed))).all() and (uid[original] == line[original]).all()
    # Clone exactly copies _t. Spatial split adds a continuous sample to _t even
    # with temporal optimization disabled. The test detects surviving descendants,
    # not a count of birth operations. Equal-by-chance values are not detected.
    marked = stamp != t0[line]
    assert not (marked & original).any()
    r = np.exp(v[4].detach().numpy()).max(-1) / scale
    sigma_min = cfg['percent_dense'] / scale
    rows = {}
    for i in [*cfg['dynamic_actor_ids'], None]:
        s = seed == i if i else np.ones(len(seed), bool)
        k = tag == i if i else np.ones(len(tag), bool)
        roots, counts = np.unique(line[k], return_counts=True)
        h = {}
        for step in np.unique(birth[k]):
            g = k & (birth == step)
            h[str(step)] = dict(surviving=n(g), split_marker=n(g & marked))
        rows[f'a{i-1}' if i else 'all'] = dict(
            init=n(s), world_cm=q(world[s]), world_same_actor_cm=q(separate[s]),
            canonical_cm=q(local[s]), mixed=n(mixed & s), world_over_2x_local=n((world > 2 * local) & s),
            survivors=n(k), original=n(k & original), born=n(k & ~original),
            split_marker=n(k & marked), clone_only_proxy=n(k & ~original & ~marked),
            distinct_roots=len(roots), max_family=int(max(counts, default=0)), by_birth=h,
            sigma_max_cm=q(r[k]) if n(k) else [], above_split_floor=n(k & (r > sigma_min)))
    for key in ['init', 'mixed', 'world_over_2x_local', 'survivors', 'original', 'born', 'split_marker',
                'clone_only_proxy', 'distinct_roots', 'above_split_floor']:
        assert sum(x[key] for a, x in rows.items() if a != 'all') == rows['all'][key]
    if p == BASE:
        assert len(seed) == 672078 and len(tag) == 997952
        assert n(marked) == 966 and n(original) == 651618
    return dict(schema='vehicle_seed_lineage.v1', step=d['step'], checkpoint=str(p),
                sha256=ck, receipt_sha256=receipt, root=str(J), inputs_sha256=DIGESTS,
                source_sha256=digest(Path(__file__)), numpy=np.__version__, scipy=scipy.__version__,
                torch=torch.__version__, model_per_m=scale, min_sigma_cm=100*np.sqrt(MIN_D2)/scale,
                split_floor_cm=100*sigma_min, percentiles=[25, 50, 75, 95],
                dynamic_next_uid=d['unique_rows']['dynamic']['next_uid'],
                rejected_births=d['local']['dynamic']['rejected_births'],
                method={'world_cm': 'CPU three-neighbor RMS at pooled world seeds after normalization, min squared distance 1e-7. Approximation to CUDA, no training.',
                        'world_same_actor_cm':'Same world coordinates with KNN restricted to the same actor.',
                        'canonical_cm':'KNN within actor after inverse per-timestamp box pose and native median-dimension bounds, including 8cm margin.',
                        'split_marker':'Surviving row with changed inert time slot relative to source lineage nx. Spatial split adds a random sample, clones inherit. Time LR zero. Does not count lost rows or recover number of operations.',
                        'clone_only_proxy':'New surviving row without split marker. A split with a random time that rounds back to exactly its seed time is indistinguishable.',
                        'sigma_max_cm':'Maximum principal sigma at the checkpoint over all rows per actor.'},
                actors=rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, default=BASE)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    assert __debug__ and not torch.cuda.is_initialized()
    if args.checkpoint != BASE and args.out is None:
        ap.error('Another checkpoint requires a distinct --out path')
    path = args.out or HERE / 'seed_lineage.json'
    assert path.suffix == '.json' and (args.checkpoint == BASE or path.resolve() != HERE / 'seed_lineage.json')
    data = run(args.checkpoint)
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
        f.write('\n')
    print(data['actors']['a17'], data['actors']['all'], digest(path))

