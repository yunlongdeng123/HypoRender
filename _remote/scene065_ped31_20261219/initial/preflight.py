"""Recompute the source split and verify S1 step-zero inputs without torch."""
import json
import resource
import time
from pathlib import Path

import numpy as np

import guard as g
from guard import digest, require, _read


def ply(path):
    with path.open('rb') as f:
        header = [f.readline().decode('ascii').strip() for _ in range(14)]
        n = int(header[2].split()[-1])
        require(header[:3] == ['ply', 'format binary_little_endian 1.0', f'element vertex {n}']
                and header[3:] == [f'property float {k}' for k in ('x','y','z','nx','ny','nz')] +
                [f'property uchar {k}' for k in ('red','green','blue')] +
                ['property float time','end_header'], f'unexpected PLY layout {path}')
        a = np.fromfile(f, dtype='<6f4,3u1,<f4')
    require(n == len(a) and np.isfinite(a['f0']).all() and (a['f0'][:,3:] == a['f2'][:,None]).all(), 'PLY timestamps')
    raw = np.rint(a['f2']/.02 + 99).astype(int)
    require(((0 <= raw) & (raw < 199)).all() and np.allclose((raw-99)*.02,a['f2'],rtol=0,atol=1e-6), 'off-grid source')
    return a, raw


def seeds(root, cfg):
    prior = _read(root/'../editable_pair_20261127/preparation.json')
    native = Path(prior['source_campaign'])/'inputs/native'
    names = ['points3d.ply'] + [f'points3d_dynamic_{k:03d}.ply' for k in cfg['dynamic_actor_ids']]
    require(set(names) == set(prior['initialization']) == {p.name for p in (root/'inputs').glob('points3d*.ply')}, 'PLY roster')
    counts = {}
    for name in names:
        origin, dest = native/name, root/'inputs'/name
        entry = prior['initialization'][name]
        require(digest(origin) == entry['source_sha256'] and digest(dest) == entry['filtered_sha256'], 'PLY provenance '+name)
        a, raw = ply(origin)
        b, actual = ply(dest)
        keep = raw%5 != 4
        require(len(b) and not np.any(actual%5 == 4) and not np.any(b['f1']), 'holdout/appearance in '+name)
        require(a[keep].tobytes() == b.tobytes(), 'not an exact training subset '+name)
        counts[name] = dict(source=len(a), excluded=int((~keep).sum()), train=len(b),
                            raw_count=len(np.unique(actual)), heldout=0, nonzero_rgb=0)
        del a,b,actual,keep,raw
    return counts


def audit(root):
    cfg = _read(root/'config_C.json')
    require(cfg['testhold'] == 5 and Path(cfg['source_path']) == root/'inputs', 'split or path mismatch')
    files = ['config_C.json','inputs/transform_matrix.txt','checks/native_capture_mask.npz','checks/native_selection.json',
             'evidence/road_initialization_latest.json','cache/road_map.npz','engine/scene/waymo_loader2.py',
             'base_code/front3_data.py','base_code/prepare_pair.py','code/models.py','code/capture_box_init.py',
             '../joint_layers_shadow_20261129/ops/prepare_cpu.py','../joint_layers_shadow_20261129/code/common.py',
             '../editable_pair_20261127/preparation.json', g.TRACKS, g.POSES, cfg['front3_views']]
    start = time.perf_counter()
    result = seeds(root,cfg)
    files.extend('inputs/'+k for k in result)
    print('Verified native PLY replay',len(result),flush=True)
    road = root/'cache/road_map.npz'
    require(digest(road) == digest(root/'../joint_layers_shadow_20261129/cache/road_map.npz'), 'road cache')
    road_code = (root/'../joint_layers_shadow_20261129/ops/prepare_cpu.py').read_text()
    require('TRAIN=[r for r in range(199) if r%5!=4]' in (root/'../joint_layers_shadow_20261129/code/common.py').read_text() and
            'if raw in TRAIN:\n        allpoints.append(' in road_code and road_code.count('allcolors.append(') == 1 and
            'allcolors.append(gt[:,xy[road,1],xy[road,0]].T)' in road_code, 'road source code')
    with np.load(road,allow_pickle=False) as z:
        raw = z['source_raw']
        ids = np.array(_read(root/'evidence/road_initialization_latest.json')['road_ids'], dtype=int)
        require(set(raw.tolist()) == g.TRAIN and np.isfinite(z['rgb']).all() and np.isfinite(z['xyz']).all(), 'road source')
        require((z['views'][ids] >= 2).all() and (z['rmse_m'][ids] < .12).all() and len(np.unique(ids)) == len(ids), 'road selection')
        xyz, _, _, stats = g.seed_mask(root)
        require(len(ids) == stats['observed_road_retained'] and np.allclose(z['xyz'][ids], xyz[-len(ids):], rtol=0, atol=1e-6), 'road suffix')
        road_stats = dict(rows=len(raw), source_train_raws=len(set(raw.tolist())), source_heldout=0, selected=len(ids),
                          source='Training-only road fusion code, matching archive SHA, witness rows and selected xyz verified')
    rows = _read(cfg['front3_views'])
    require(len(rows)==597 and {(r['raw'],r['camera']) for r in rows}=={(i,c) for i in range(199) for c in g.NAMES},'front3 observations')
    require(digest(cfg['front3_views']) == cfg['front3_views_sha256'],'front3 calibration')
    require(all((root/'cache'/f'road_target_{r:03d}.npz').is_file() for r in g.TRAIN),'road target missing')
    split = dict(train=len(g.TRAIN)*3, validation=(199-len(g.TRAIN))*3, train_rule='raw % 5 != 4',
                 legacy_train_flags=sum(r['train'] for r in rows),
                 legacy_disagreements=sum(r['train']!=(r['raw'] in g.TRAIN) for r in rows))
    hashes = {str(k):digest(root/k) for k in files}
    hashes.update({'@'+n:digest(g.HERE/n) for n in ('guard.py','preflight.py')})
    receipt = dict(status='PASS_CPU_INPUTS', root=str(root), static=stats, plys=result, road=road_stats,
                   split=split, sha256=hashes, elapsed_s=round(time.perf_counter()-start,2),
                   rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (g.HERE/'gate.json').open('x') as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps(g.verify(root)),flush=True)


if __name__ == '__main__':
    audit(g.OLD)
