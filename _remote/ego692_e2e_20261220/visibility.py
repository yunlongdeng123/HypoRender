"""Offline FRONT occlusion sensitivity. Labels select masks, never model inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import time
import cv2
import numpy as np
from observation import BASE, load

PILOT = BASE / 'gpu/pilot1/uniad'
TRACKS = BASE.parent / 'ego_ped_search_20261220/t692/tracks.json'
SOURCE = '91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8'
TARGET = '9tWcSOmR5vZDNsHHEMTrJA'
ANCHORS = (70, 80, 90, 96)
# Fixed to this scene's original FRONT calibration. Validate rectified K below.
K = np.array([[2071.3932896281076, 0., 952.3805527835524],
              [0., 2071.3932896281076, 653.8669872813746], [0., 0., 1.]])
D = np.array([.05036108992329593, -.3486531774617277, .0016151730124412522,
              -.000933743404202468, 0.])
FILL = 127


def rect(box, new_k):
    x, y, r, b = box
    corners = np.float64([[x, y], [r, y], [r, b], [x, b], [x, y]])
    edges = np.linspace(corners[:-1], corners[1:], 101).reshape(-1, 1, 2)
    q = cv2.undistortPoints(edges, K, D, P=new_k).reshape(-1, 2)
    return [*map(int, np.floor(q.min(0))), *map(int, np.ceil(q.max(0)))]


def masks():
    logs = json.loads(TRACKS.read_bytes())
    if logs['sha256'] != SOURCE:
        raise ValueError('incorrect Waymo scene')
    out = {}
    for n in ANCHORS:
        p = json.loads((BASE / 'full' / f'raw{n:03d}.json').read_bytes())
        f = logs['frames'][n]
        if f['raw'] != n or p['source'] != SOURCE or p['projection'] != 'full-height-v2':
            raise ValueError('label to packet mismatch')
        new_k = np.array(p['state']['cam_params']['FRONT']['K'])
        scale = 880 / 1280
        np.testing.assert_allclose(new_k, np.array([
            [scale, 0, 140 + (scale - 1)/2], [0, scale, 10 + (scale - 1)/2],
            [0, 0, 1]]) @ K, rtol=0, atol=1e-5)
        pedestrians = [rect(box, new_k) for kind, _, box in f['camera']['1'] if kind == 2]
        target = rect(f['objects'][TARGET]['views']['1'], new_k)
        x, y, r, b = target
        w = r - x
        if not (target in pedestrians and 160 <= x < r <= 1440 and 20 <= y < b <= 880):
            raise ValueError('missing or clipped target')
        # Same y, width and height. Keep eight pixels clear of every labelled pedestrian.
        candidates = [x + sign * (w + gap) for gap in (8, 16, 32, 64) for sign in (-1, 1)]
        def clear(left):
            return (160 <= left <= 1440 - w and
                    all(left + w + 8 <= l or left >= right + 8 or
                        b + 8 <= top or y >= bottom + 8 for l, top, right, bottom in pedestrians))
        left = next(v for v in candidates if clear(v))
        out[n] = dict(full=None, target=target, control=[left, y, left + w, b],
                      area_px=w*(b-y), pedestrian_labels=len(pedestrians))
    return out


def diff(plan, reference):
    delta = np.asarray(plan) - np.asarray(reference)
    if delta.shape != (6, 2) or not np.isfinite(delta).all():
        raise ValueError('invalid plan difference')
    norms = np.linalg.norm(delta, axis=1)
    return dict(delta_xy_m=delta.tolist(), waypoint_l2_m=norms.tolist(),
                mean_m=float(norms.mean()), max_m=float(norms.max()),
                endpoint_delta_m=delta[-1].tolist(), endpoint_l2_m=float(norms[-1]))


def run(output, boxes):
    from policy import torch, SEED, open_model, check_plan, sha
    def reseed():
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
    if output.exists():
        raise FileExistsError(output)
    start = time.monotonic()
    reseed()
    torch.cuda.reset_peak_memory_stats()
    model, offset = open_model('uniad', 'cuda')
    meta = dict(model='uniad', device='cuda', seed=SEED, blind=False,
                adapter=sha(BASE/'uniad/adapter.py'), loader=sha(BASE/'observation.py'),
                script=sha(BASE/'policy.py'), frame='ego_forward_left',
                plan_dt=.5, sampling_hz=2, offset=offset.tolist())
    report = dict(pilot_contract=meta, probe_sha256=sha(Path(__file__)),
                  source=SOURCE, target_id=TARGET, tracks_sha256=sha(TRACKS),
                  device_name=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  scope='offline current-frame FRONT rectangle occlusion only, not deletion',
                  mask_xyxy='1600x900, exclusive right and bottom', fill_rgb=[FILL]*3,
                  history='reset and replay two unmodified frames per arm',
                  init_seconds=time.monotonic()-start, rows=[])
    with torch.no_grad():
        for n in ANCHORS:
            path = PILOT / f'{n}.json'
            pilot = json.loads(path.read_bytes())
            if any(pilot.get(k) != v for k, v in dict(meta, anchor=n).items()):
                raise ValueError(f'pilot contract changed at {n}')
            raws = [n-10, n-5, n]
            if [s['raw'] for s in pilot['steps']] != raws:
                raise ValueError('pilot history mismatch')
            row = dict(raw=n, pilot_sha256=sha(path), masks=boxes[n], arms={})
            for arm in ('full', 'target', 'control'):
                model.reset()
                reseed()
                steps = []
                for ref in pilot['steps']:
                    raw = ref['raw']
                    packet = BASE / 'full' / f'raw{raw:03d}.json'
                    if ref['packet'] != sha(packet):
                        raise ValueError('sensor packet changed')
                    img, info = load(raw, BASE/'full')
                    box = boxes[n][arm] if raw == n else None
                    if box is not None:
                        x, y, r, b = box
                        img['FRONT'][y:b, x:r] = FILL
                    digest = hashlib.sha256(img['FRONT'].tobytes()).hexdigest()
                    _, plan = check_plan(model.predict_action(img, info), offset)
                    error = diff(plan, ref['xy'])['max_m']
                    if box is None and error > .005:
                        raise RuntimeError(f'{n} {arm} raw{raw} replay error {error} m')
                    steps.append(dict(raw=raw, front_sha256=digest, packet=ref['packet'],
                                      pilot_max_m=error, xy=plan.tolist()))
                row['arms'][arm] = dict(steps=steps, endpoint_m=steps[-1]['xy'][-1])
            plans = {k: v['steps'][-1]['xy'] for k, v in row['arms'].items()}
            for arm in ('target', 'control'):
                row[arm+'_minus_full'] = diff(plans[arm], plans['full'])
            row['target_minus_control'] = diff(plans['target'], plans['control'])
            row['max_replay_error_m'] = max(s['pilot_max_m'] for k, v in row['arms'].items()
                                             for s in v['steps'] if s['raw'] != n or k == 'full')
            report['rows'].append(row)
            print(n, row['max_replay_error_m'], row['target_minus_full']['endpoint_l2_m'],
                  row['control_minus_full']['endpoint_l2_m'], flush=True)
    torch.cuda.synchronize()
    report.update(seconds=time.monotonic()-start, forwards=len(ANCHORS)*9,
                  cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20)
    with output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=PILOT/'visibility.json')
    parser.add_argument('--check-masks', action='store_true')
    args = parser.parse_args()
    boxes = masks()
    print(boxes, flush=True)
    if not args.check_masks:
        run(args.output, boxes)
