"""Generate the offline data for repair.html after running export_review692.py.

Place acceptance.json, metrics.json, recam/overlap.json, dispatch/state.json,
review692/frame_index.json in repair_receipts/ using the leaf names.
Link repair_frames/ to review692/frames/ on a playback machine.
Run python repair_review.py --verify-media there. No media belongs in Git.
"""
import argparse
import hashlib
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
RECORDS = HOME / 'repair_receipts'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((RECORDS / name).read_bytes())


def build(verify_media):
    index = read('frame_index.json')
    source = index['inputs']
    decision = read('state.json')
    acceptance = read('acceptance.json')
    recipe = read('overlap.json')['recipe']
    rows = read('metrics.json')
    for key, name in (('acceptance', 'acceptance'), ('metrics', 'metrics'),
                      ('decision', 'state'), ('overlap', 'overlap')):
        assert sha(RECORDS / (name + '.json')) == source[key + '_sha256']
    assert all(source[k] == v for k, v in acceptance.items() if k in source)
    assert decision['passed'] == acceptance['passed']
    assert decision['failed'] == acceptance['failed']
    assert decision['phase'] == 'quality_rejected' and not decision['drive_executed']
    assert {a['arm'] for a in decision['archives'] if a['verified']} == set(rows) | {'decision'}
    assert index['stages'] == ['camera', 'native', 'qwen', 'recam']
    assert index['cameras'] == [1, 0, 2] and index['tile'] == [960, 640]
    assert recipe['windows'] == [[0, 120], [77, 197]] and recipe['cut_raw'] == 99
    assert len(index['rows']) == 198 and len(set(r['sha256'] for r in index['rows'])) == 198
    assert index['verified_rgb'] == 1782
    payload = {'accepted': acceptance, 'completed': decision['utc'], 'recipe': recipe,
               'boxes': [], 'rows': {}, 'sha': []}
    for i, r in enumerate(index['rows']):
        assert i == r['raw'] and r['file'] == f'raw{i:03d}.jpg'
        if verify_media:
            from PIL import Image
            file = HOME / 'repair_frames' / r['file']
            assert file.stat().st_size == r['size'] and sha(file) == r['sha256'], file
            with Image.open(file) as sheet:
                assert list(sheet.size) == index['sheet'] == [2880, 2560]
                sheet.load()
        payload['boxes'].append(r['person_hits_bounds'])
        payload['sha'].append(r['sha256'])
    for arm, seq in rows.items():
        assert len(seq) == 594
        compact = []
        for ix, r in enumerate(seq):
            i, c = divmod(ix, 3)
            assert (i, c) == (r['raw'], r['camera'])
            assert ('psnr' in r) == ('ssim' in r) == (i % 5 == 4)
            assert bool(r.get('hits')) == (str(c) in payload['boxes'][i])
            compact.append({k: round(v, 7) for k, v in r.items() if k not in ('raw', 'camera')})
        payload['rows'][arm] = compact
    js = 'window.REVIEW692=' + json.dumps(payload, separators=(',', ':'), allow_nan=False) + ';\n'
    (HOME / 'repair_frames.js').write_bytes(js.encode())
    print('frames', len(index['rows']), 'media_verified', verify_media, 'script_bytes', len(js))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-media', action='store_true')
    build(parser.parse_args().verify_media)
