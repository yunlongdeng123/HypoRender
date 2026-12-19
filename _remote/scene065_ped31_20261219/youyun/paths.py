"""Verify migrated S1 assets. Recreate only a missing trajectory alias, by opt-in."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
from core.spec import BASE, RUNTIME as R, sha, verify

ORIGINAL = Path('/root/autodl-tmp/codex_tmp/waymo_val065_allframes_20261109_r1/inputs')
EXPECTED = P.parent/'editable_pair_20261127/frozen_evidence'
BINDING = '35ef995716f27bfa6cfb5654de50e9b10e5118c3099df7b6430fecfaf1957297'
# Each digest binds sorted (relative path, SHA256) pairs from the G1 source
# frozen_evidence_sha256.json. The 199 observations also match source_freeze.json.
PINS = {
    'observations': '2643f7ce969b08a109804e310423ffcfb9fac9d6b16a239a55899c0cf1ca4b0a',
    'calib': 'a95b354f65401abb2aa14ec600e87a07113b48ae4f98bdc6f5d96f4a71da88fe',
    'dynamic_image': 'f75cb1edcc2e09780b341c9cfd7906fd323b26c6a3c200b8fb663d528aa0de41',
    'dynamic_masks': '4023e35f5b9b878e91ca03911768ce21c3745319048377ccaa95b6e2fc2d09a6',
    'image': '68621904d934948fe4932e461d335111ecb34833f96b38c4410c9a2e4ade16fa',
    'mask': '08e81e33e612225a5bb409dbe8c8274aa0b5757f314661344c54b5a195e1688b',
    'pose': '0ce7a1949d13b56ead2fbdd6db5e87b0ba3f988645adbda8cb5062bbfc094c05',
    'sky': 'ae1721603d751cb752d1202523f9a317f6b8a4b2de4e1f822f9982111f3038a2',
    'timestamp': '6f1461a8d841eb5554a9fc14358fd4f931744b22eb9a664ce1df71a6d3ad15bc',
    'velodyne': 'c9ce951501b4f4c1510728f0e024b04f66fb4ffcf48e220570f29094e69861c9'
}


def digest(rows):
    return hashlib.sha256(json.dumps(sorted(rows.items()), separators=(',', ':')).encode()).hexdigest()


def group(base, name):
    files = sorted(f for f in (base/name).rglob('*') if f.is_file())
    rows = {str(f.relative_to(base)): sha(f) for f in files}
    if len(rows) != 199 or digest(rows) != PINS[name]:
        raise ValueError((name, len(rows), digest(rows)))
    return {'count': len(rows), 'sha256': digest(rows)}


def check(restore=False):
    if sys.flags.optimize or verify() != BINDING:
        raise RuntimeError('Wrong runtime or Python flags')
    cfg = json.loads((R/'config_C.json').read_bytes())
    root = Path(cfg['editable_observations'])
    assert root == EXPECTED and root.parent.resolve() == root.parent and not root.is_symlink()
    target = root/'observations'
    before = os.path.lexists(target)
    groups = {k: group(ORIGINAL if k == 'observations' else R/'inputs', k) for k in PINS}
    timeline = sha(R/'inputs/explicit_timeline.json')
    equal = sha(BASE/'ops/run_front3.py')
    assert timeline == '8bb9b7a114421ff8093a97343d0270d8e059d263645078157581b348b4774a3a'
    assert equal == 'f38b3ce835361a727b549d513dd30a9dd0642f8bddc897304a0c9baeb9d7ed4e'
    if not before and restore:
        root.mkdir(exist_ok=True)
        target.symlink_to(ORIGINAL/'observations', target_is_directory=True)
    if not target.is_dir():
        raise FileNotFoundError(f'{target} missing. Use paths.py --restore after checking the migration.')
    assert group(root, 'observations') == groups['observations']
    cache = R/'cache'
    files = ['road_map.npz', 'shadow_reference.npz']
    for r in range(199):
        files.extend([f'camera_{r:03d}.npz', f'shadow_domains/{r:03d}.npz'])
        if r % 5 != 4:
            files.extend([f'road_target_{r:03d}.npz', f'shadow_targets/{r:03d}.npz'])
    import zipfile
    for f in files:
        with zipfile.ZipFile(cache/f) as z:
            assert z.namelist() and z.testzip() is None, f
    return dict(binding=BINDING, manifest_files=len(json.loads((R/'manifest.json').read_bytes())['files']),
                restored_observation_link=not before, linked_path=str(target), source=str(target.resolve()),
                groups=groups, files_verified=199*len(groups), timeline=timeline, recovery_module=equal,
                validated_archives=len(files), cache_sha256=digest({f: sha(cache/f) for f in files}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restore', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.restore), indent=2))
