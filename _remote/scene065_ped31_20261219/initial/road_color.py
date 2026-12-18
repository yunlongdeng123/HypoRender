"""Replace only road SH0 colors with training medians outside the pedestrian guard."""
from pathlib import Path

import numpy as np

if __package__:
    from . import guard as g
else:
    import guard as g

C0 = 0.28209479177387814
ROWS_SHA = 'b3cc5244929eed748f79415e2622f37055b0629a7031b2d652403581cd2814d5'
RGB_SHA = 'a2ef96c02575e4b961cc8185db6b353e12929badae1ca6b0d21eaadcc4f0141c'


def plan(root):
    root = Path(root).resolve()
    gate = g._read(g.HERE/'gate.json')
    stats = gate['static']
    path = g.HERE/'road_replay.json'
    rule = g._read(path)
    g.require(root == Path(gate['root']) and rule['status']=='TRAIN_ROAD_REPLAY' and
              rule['gate_sha256']==g.digest(g.HERE/'gate.json') and rule['original_max_abs_rgb']==0 and
              rule['raw_train_count']==len(g.TRAIN), 'unverified training medians')
    for name, h in rule['code_sha256'].items():
        g.require(g.digest(g.HERE/name)==h, 'road replay code changed')
    for name in ('cache/road_map.npz','evidence/road_initialization_latest.json'):
        g.require(g.digest(root/name)==gate['sha256'][name], 'road inputs changed')
    source_ids = np.asarray(g._read(root/'evidence/road_initialization_latest.json')['road_ids'],np.int64)
    with np.load(root/'cache/road_map.npz',allow_pickle=False) as z:
        xyz, rgb = z['xyz'][source_ids], z['rgb'][source_ids]
    n = len(source_ids)
    g.require(n == rule['selected'] == stats['observed_road_retained'], 'road suffix length')
    rows = np.array(sorted(map(int,rule['corrections'])),np.int64)
    corrected = np.array([rule['corrections'][str(i)] for i in rows],np.float32)
    g.require(g._sha(rows)==ROWS_SHA and g._sha(corrected)==RGB_SHA, 'road median replay differs')
    g.require(len(rows)==rule['updated_rows'] and rows.min()>=0 and rows.max()<n, 'road updates')
    before = (rgb-.5)/C0
    after = before.copy()
    after[rows] = (corrected-.5)/C0
    g.require(np.isfinite(after).all() and (after[rule['fallback_zero_sh']]==0).all(), 'invalid fallback')
    report = dict(source_sha256=g.digest(path), rows_sha256=ROWS_SHA, corrected_rgb_sha256=RGB_SHA,
                  selected=n, total_training_samples=rule['contributors'], excluded=rule['excluded'],
                  affected=rule['affected_rows'], updated=len(rows), zero_sh=len(rule['fallback_zero_sh']),
                  original_max_abs_rgb=rule['original_max_abs_rgb'], replay_peak_kib=rule['rss_peak_kib'])
    return stats, xyz, rows, before, after, report


def clean_color(static,root):
    """Run after clean_static, once, before optimizer updates or renderer setup."""
    import torch
    stats, xyz, rows, before, after, report = plan(root)
    n = len(xyz)
    g.require(not static.optimizer.state and static.surgery is None and len(static.get_xyz)==stats['after'],
              'requires freshly pruned S1')
    for name in ('research_uid','_sgcm_lineage_ids'):
        g.require(g._sha(g._array(getattr(static,name)))==stats['kept_lineage_sha256'], 'static row order')
    g.require(np.allclose(g._array(static.get_xyz[-n:]),xyz,atol=1e-6,rtol=0), 'road suffix coordinates')
    dc = static._features_dc
    g.require(tuple(dc.shape)==(stats['after'],1,3) and dc.dtype==torch.float32, 'S1 SH0 layout')
    g.require(np.allclose(g._array(dc[-n:,0]),before,atol=2.e-6,rtol=0), 'previously modified SH0')
    # Sparse writes only, to channel zero of the verified road suffix.
    with torch.no_grad():
        index = torch.as_tensor(rows+len(dc)-n,device=dc.device)
        dc[index,0,:] = torch.as_tensor(after[rows],device=dc.device,dtype=dc.dtype)
    g.require(np.allclose(g._array(dc[-n:,0]),after,atol=2.e-6,rtol=0), 'road SH0 update')
    return dict(status='TRAIN_ONLY_ROAD_SH0_CLEANED', optimizer_updates=0, **report)


if __name__ == '__main__':
    import json
    stats, xyz, rows, before, after, report = plan(g.OLD)
    xyz_all,ids,reject,seed = g.seed_mask(g.OLD)
    g.require(seed == stats and np.allclose(xyz_all[~reject][-len(xyz):],xyz,atol=1e-6,rtol=0),
              'post-prune road suffix differs')
    g.require(np.array_equal(np.flatnonzero((before!=after).any(1)),rows), 'changed row selection')
    result = dict(status='CPU_ROAD_PLAN_VERIFIED', code_sha256=g.digest(__file__), **report)
    print(json.dumps(result,indent=2))
    with (g.HERE/'road_color.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
