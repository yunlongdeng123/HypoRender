"""Native, unlabelled plates from frozen evaluation images. Run --check or 5 or 10."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
if os.nice(0) < 15:
    os.nice(15 - os.nice(0))

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
WORK = Path('/root/autodl-tmp/_wsjob')
OUT = WORK / HERE.parents[1].name / 'plates'
ARMS = [('B0', 'L', 's1_vehicle_lr_20261228'), ('B1', 'K', 's1_vehicle_knn_20261229'),
        ('B2', 'P', 's1_vehicle_staged_20261229'), ('B1+B2', 'Q', 's1_vehicle_joint_20261229')]
KEYS = ['a17_044_F', 'a3_079_R', 'a3_084_F', 'a17_049_R']
OMNI = 'a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, sources, expected=None, size=None):
    data = path.read_bytes()
    h = digest(data)
    if (expected is not None and expected != h) or (size is not None and size != len(data)):
        raise ValueError(f'Invalid SHA or byte count: {path}')
    if sources.setdefault(str(path), h) != h:
        raise ValueError(f'Input changed during verification: {path}')
    return data


def decode(data, shape):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != shape or image.dtype != np.uint8:
        raise ValueError(f'Expected uint8 image of shape {shape}')
    return image


def example(directory, report, name, key, shape, sources):
    entry, = [e for e in report['examples'] if e['key'] == key]
    assert entry['file'] == name
    return decode(checked(directory / name, sources, entry['sha'], entry['bytes']), shape)


def prepare(k, check):
    arms = ARMS[:2] if check else ARMS
    step = k * 1000
    sources, checkpoints, paths, boxes = {}, {'OmniRe': OMNI}, {}, {}
    tags = {label: f'{prefix}{k:02}' for label, prefix, _ in arms}
    tags['OmniRe'] = 'Omni'
    base = tags['B0']
    picks = {key: {'rgb': {}, 'alpha': {}} for key in KEYS}

    def keep(key, kind, label, image):
        existing = picks[key][kind].setdefault(label, image.copy())
        if not np.array_equal(existing, image):
            raise ValueError(f'Pixel disagreement: {key}, {kind}, {label}')

    for label, _, folder in arms[1:]:
        tag = tags[label]
        d = ROOT / folder
        fig = WORK / folder / 'figures'
        q = json.loads(checked(d / ('quality_lr.json' if k == 5 else f'quality_lr_{tag}.json'), sources))
        o = json.loads(checked(d / f'overlap_{tag}.json', sources))
        checked(d / 'eval_lr.py', sources, q['source'])
        checked(d / 'overlap.py', sources, o['source'])
        assert q['step'] == step and q['order'] == [base, tag, 'Omni']
        assert q['example_order'] == ['real', *q['order']] and o['order'] == [base, tag]
        assert q['checkpoints']['Omni'] == OMNI and len(q['rows']) == 377
        screens, scores = {}, {}
        for name, sub in (('B0', ARMS[0][2]), (label, folder)):
            t = tags[name]
            sp = ROOT / sub / f'screen_{t}.json'
            screens[name] = json.loads(checked(sp, sources, o['sources'][str(sp)]))
            run = WORK / sub / 'score' / t
            m = json.loads(checked(run / 'manifest.json', sources, q['inputs'][t]))
            h = q['checkpoints'][t]
            assert m['step'] == step and m['status'] == 'PASS' and m['resolution'] == [960, 640]
            assert m['held'] == list(range(4, 199, 5)) and m['views'] == 117
            assert screens[name]['checkpoint'] == h == m['checkpoint'] == checkpoints.setdefault(name, h)
            paths[name] = m['checkpoint_path']
            scores[name] = (run / 'pred' if k == 5 else run, m)

        for key in KEYS:
            actor, raw, camera = key.split('_')
            row, = [r for r in q['rows'] if r['key'] == key]
            assert (actor, int(raw), camera) == (row['actor'], row['raw'], row['camera'])
            box = boxes.setdefault(key, row['xyxy'])
            assert box == row['xyxy']
            x0, y0, x1, y1 = box
            w, h = x1 - x0, y1 - y0
            assert 0 <= x0 < x1 <= 960 and 0 <= y0 < y1 <= 640
            pair = f'{tag}_{key}.png'
            rgb = example(fig, q, pair, key, (h, 4*w, 3), sources)
            iso = example(fig, o, 'isolated_' + pair, key, (h, 4*w, 3), sources)
            for name, tile in zip(('GT', 'B0', label, 'OmniRe'), np.split(rgb, 4, axis=1)):
                keep(key, 'rgb', name, tile)
            parts = np.split(iso, 4, axis=1)
            for j, name in enumerate(('B0', label)):
                folder_pred, m = scores[name]
                cam = {'F': 'CAM_FRONT', 'R': 'CAM_FRONT_RIGHT'}[camera]
                filename = f'{raw}_{cam}.png'
                obs = m['files'][filename]
                assert (obs['raw'], obs['camera']) == (int(raw), cam)
                pred = decode(checked(folder_pred / filename, sources, obs['native']), (640, 960, 3))
                keep(key, 'rgb', name, pred[y0:y1, x0:x1])
                entry = screens[name]['examples'][key]
                assert entry['xyxy'] == box
                solo = decode(checked(Path(entry['file']), sources, entry['sha'], entry['bytes']), (h, 2*w, 3))
                assert np.array_equal(parts[j], solo[:, :w]) and np.array_equal(parts[2+j], solo[:, w:])
                alpha = parts[2+j]
                assert np.all(alpha == alpha[:, :, :1])
                keep(key, 'alpha', name, alpha[:, :, 0])

    assert len(set(checkpoints.values())) == len(arms) + 1
    files, data = [], {}
    names = [a[0] for a in arms]
    for key in KEYS:
        for kind, panels in picks[key].items():
            order = ['GT', *names, 'OmniRe'] if kind == 'rgb' else names
            assert set(order) == set(panels)
            image = np.concatenate([panels[name] for name in order], axis=1)
            ok, encoded = cv2.imencode('.png', image)
            assert ok
            blob = encoded.tobytes()
            assert np.array_equal(image, decode(blob, image.shape))
            filename = f'{key}_{kind}.png'
            data[filename] = blob
            files.append(dict(key=key, kind=kind, file=filename, bytes=len(blob), sha=digest(blob),
                              order=order, checkpoints={n: checkpoints[n] for n in order if n != 'GT'},
                              tags={n: tags[n] for n in order if n != 'GT'}, xyxy=boxes[key],
                              width=image.shape[1], height=image.shape[0], tile_width=image.shape[1]//len(order)))
    report = dict(step=step, files=files, sources=sources, checkpoints=checkpoints, tags=tags,
                  checkpoint_paths=paths, source=digest(HERE.read_bytes()), omni_step=40000,
                  format='Native RGB and single-channel isolated actor alpha, lossless uint8 PNG, xyxy exclusive end')
    return report, data


def run(k, check):
    report, data = prepare(k, check)
    if not check:
        folder = OUT / str(k)
        folder.mkdir(exist_ok=True, parents=True)
        data['manifest.json'] = (json.dumps(report, indent=2, ensure_ascii=False) + '\n').encode()
        for name, blob in data.items():
            path = folder / name
            if path.exists() and path.read_bytes() != blob:
                raise FileExistsError(f'Refusing to replace existing data: {path}')
        for name, blob in data.items():
            path = folder / name
            if not path.exists():
                with path.open('xb') as stream:
                    stream.write(blob)
            checked(path, {}, digest(blob), len(blob))
        print(folder, 'manifest_sha256', digest(data['manifest.json']))
    print('CHECK L/K in memory' if check else 'PASS L/K/P/Q', report['step'],
          'sources', len(report['sources']), 'plates', len(report['files']),
          'png_bytes', sum(x['bytes'] for x in report['files']))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to preserve validation')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('k', nargs='?', type=int, choices=[5, 10])
    parser.add_argument('--check', action='store_true', help='Validate available L/K pairs in memory only')
    args = parser.parse_args()
    if args.k is None and not args.check:
        parser.error('provide a stage (5 or 10) or --check')
    for stage in ([args.k] if args.k else [5, 10]):
        run(stage, args.check)
