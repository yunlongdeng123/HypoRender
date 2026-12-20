"""Build the local report or the publication copy with no media dependencies."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_bytes())


def build(dest, media=None):
    data = load('gpu/summary.json')
    depth = load('gpu/view_probe.json')
    assert depth['target'] == data['visibility']['target_id']
    assert depth['frames'] == [s['raw'] for s in data['samples']] == [70, 80, 90, 96]
    assert data['audit']['verified'] and data['audit']['ticks'] == 9331
    assert len(data['results']) == 16 and len(data['heads']['rows']) == 15
    assert all(r['device'] == 'cuda' for r in data['results'] + data['short']['results'])
    assert [r['raw'] for r in data['heads']['rows']] == [r['raw'] for r in data['short']['results']]
    data['depth'] = depth['summary']
    audit = load('gpu/mask_tracking.json')
    assert audit['source_sha256'] == hashlib.sha256((ROOT/'gpu/summary.json').read_bytes()).hexdigest()
    assert audit['front_image_digests_checked'] == 36
    data['tracking'] = audit['rows']
    images = {}
    if media:
        for key, expected in data['images'].items():
            photo = media / ('raw%03d_FRONT.png' % int(key))
            assert hashlib.sha256(photo.read_bytes()).hexdigest() == expected
            images[key] = photo.resolve().as_uri()
    # The source JSON retains numerical checks and histories. Only embed what the viewer uses.
    rows = data['visibility']['rows']
    data['visibility'] = {'rows': [dict(raw=r['raw'], masks=r['masks'],
        arms={k: {'endpoint_m': a['endpoint_m']} for k, a in r['arms'].items()},
        target_minus_full=r['target_minus_full'], control_minus_full=r['control_minus_full'])
        for r in rows]}
    data['short'] = {'results': [{'plan': {'end_x': r['plan']['end_x']}} for r in data['short']['results']]}
    del data['audit']
    page = (ROOT / 'gpu_viewer.html').read_text('utf-8')
    page = page.replace('DATA_SOURCE', json.dumps(data, separators=(',', ':'), allow_nan=False))
    page = page.replace('CAMERA_PATHS', json.dumps(images)).replace('SRC_DIR/', '../../../_remote/' + ROOT.name + '/')
    if not media:
        assert 'file:///' not in page
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'index.html').write_bytes(page.encode('utf-8'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('dest', type=Path)
    cli.add_argument('--media', type=Path)
    args = cli.parse_args()
    build(args.dest, args.media)
