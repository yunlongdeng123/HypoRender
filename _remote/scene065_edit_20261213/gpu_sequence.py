"""Render the frozen scene-065 plan with S1 35K. The queue owns the GPU gate.

Run with drivingeditor/bin/python -Bu gpu_sequence.py MODE NEW_DIRECTORY.
Each public query receives only its current absolute world state. The fixed
raw070 appearance donors are offline assets, not causal online observations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from scene import ALIAS, CAMS, NAMES, P0, ROOT, SHA, World, read, save, sha


PLAN = 'd5f8c3c93a4d2ae7793747bd7b03332f49666c3d86c74ad41d7e93bec4324373'
ROAD = '3c860ea743dcb36cbacd8f7dbdca38342a0b59c221f3057389b6a7fd2d934c0f'
PROBE = ('base', 'a9_3', 'both_5', 'E4_048', 'delete_a9', 'delete_a3', 'E5_042', 'base_restore')
MODES = ('probe', 'engineering', 'formal')
SHAPE = (320, 480)
PARTS = ('static', *P0)
LABELS = ALIAS.copy()
LABELS[255] = 'background'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def schedule(plan, mode):
    records = {r['key']: r for r in plan['records']}
    check(len(plan['records']) == len(records) == 257, 'Wrong plan size or duplicate keys')
    check({k for k, r in records.items() if r['contacts']} == {'a9_5'}, 'Unexpected contacts')
    windows = {}
    for case in ('E4', 'E5'):
        windows[case] = [f'{case}_{i:03d}' for i in range(121)]
        for i, k in enumerate(windows[case]):
            r = records[k]
            check(r['group'] == case and r['request']['timestamp'] == i/10, 'Wrong clock at '+k)
    if mode == 'probe':
        return list(PROBE), CAMS
    if mode == 'engineering':
        return windows['E4'], ('front',)
    check(mode == 'formal', 'Unknown mode')
    keys = (['base', 'a9_1', 'a9_3', 'both_5', 'a20_2'] + windows['E4'] +
            ['delete_a9', 'delete_a3', 'a3_forward', 'a3_lateral', 'a3_yaw', 'a3_joint',
             'ego_yaw', 'ego_side', 'ego_a9'] + windows['E5'])
    check(len(keys) == 256 and set(keys) == set(records)-{'a9_5'}, 'Wrong formal coverage')
    return keys, CAMS


def load_inputs():
    check(sha(ROOT/'plan.json') == PLAN and sha(ROOT/'road.npz') == ROAD, 'Frozen inputs changed')
    plan = read(ROOT/'plan.json')
    check(plan['source'] == read(ROOT/'inputs.json'), 'Plan and raw070 roster disagree')
    return plan


def cpu_index():
    table = {}
    for camera in CAMS:
        body = read(ROOT/'cpu'/camera/'done.json')
        check(body['binding']['plan.json'] == PLAN and body['restored'], 'Stale CPU index')
        for row in body['rows']:
            check(row['camera'] == camera, 'Wrong CPU camera')
            table[camera, row['key']] = row['sha']
    return table


def compare_cpu(view, camera, key, index):
    """Compare native surfaces only. The CPU reference never enters render()."""
    path = ROOT/'cpu'/camera/(key+'.npz')
    expected = index[camera, key]
    check(sha(path) == expected, 'CPU capture changed at '+str(path))
    with np.load(path, allow_pickle=False) as arrays:
        ref = dict(arrays)
    a = np.abs(view['alpha'] - ref['alpha'])
    rgb = cv2.absdiff(view['native_rgb'], ref['rgb'])
    owners = ALIAS[ref['owner']]
    owners[ref['alpha'] <= .15] = 'background'
    common = (view['alpha'] > .15) & (ref['alpha'] > .15)
    z = np.abs(view['depth'][common] - ref['depth'][common])
    check(z.size and np.isfinite(z).all(), 'Missing depth support')
    errors = dict(rgb_mae=float(rgb.mean()), rgb_max=int(rgb.max()),
                  alpha_mae=float(a.mean()), depth_mae_m=float(z.mean()),
                  depth_p99_m=float(np.percentile(z, 99)), depth_pixels=int(z.size),
                  owner_mismatch_pixels=int(np.count_nonzero(owners != view['owner'])))
    # Implementation sanity limits, not a quality score. Depth edges can have
    # large individual errors from float rounding and raster tie order.
    check(errors['rgb_mae'] < 1 and errors['alpha_mae'] < .005 and
          errors['depth_p99_m'] < .1 and errors['owner_mismatch_pixels'] < .005*common.size,
          f'CPU/GPU disagreement at {camera}/{key}: {errors}')
    return dict(errors, reference_sha256=expected)


def geometry(view, actors):
    for field in ('native_rgb', 'rgb', 'control'):
        rgb = view[field]
        check(rgb.shape == SHAPE+(3,) and rgb.dtype == np.uint8, 'Bad RGB: '+field)
    out = {k: view[k] for k in ('depth', 'alpha', 'confidence', 'K', 'T_map_camera')}
    for k, values in out.items():
        shape = {'K': (3, 3), 'T_map_camera': (4, 4)}.get(k, SHAPE)
        check(values.shape == shape and np.isfinite(values).all(), 'Invalid '+k)
    check(view['depth'].min() >= 0 and 0 <= view['alpha'].min() <= view['alpha'].max() <= 1.00001,
          'Invalid depth or opacity')
    check(view['stats']['outside_support_changes'] == 0 and
          not (view['repair_mask'] & view['prior_mask']).any(), 'Unexpected appearance changes')
    # Compact public strings only for storage. Keep a separate background code.
    labels = view['owner']
    tags = np.zeros(SHAPE, 'uint8')
    tags[view['alpha'] <= .15] = 255
    for name, tag in NAMES.items():
        meta = view['visibility'][name]
        check(meta['active'] == (name in actors) and (meta['active'] or not meta['pixels']),
              'Bad presence for '+name)
        if meta['pixels']:
            mask = labels == name
            check(int(mask.sum()) == meta['pixels'] and (view['alpha'][mask] > .15).all(),
                  'Bad visibility for '+name)
            tags[mask] = tag
    check(np.array_equal(LABELS[tags], labels), 'Unregistered or inconsistent pixel owner')
    out['owner'] = tags
    out.update({k: a for k, a in view.items() if k.endswith('_mask')})
    return out


def layers(view, actors):
    """Recompose in linear model space using joint visible contributions."""
    check(set(view['parts']) == set(PARTS), 'Missing independent layer')
    arrays = {k: view[k] for k in ('env', 'environment', 'other', 'rgb_linear', 'static_rgb')}
    total = view['environment'] + view['other']
    visible = np.zeros(SHAPE, 'f')
    stats = {}
    for name, part in view['parts'].items():
        for k in ('premul', 'alpha', 'depth', 'visible', 'contribution'):
            value = part[k]
            shape = SHAPE + (3,) if k in ('premul', 'contribution') else SHAPE
            check(value.shape == shape and np.isfinite(value).all(), f'Invalid {name}/{k}')
            arrays[name+'_'+k] = value
        a, v = part['alpha'], part['visible']
        check(0 <= a.min() <= a.max() <= 1.00001 and v.min() >= 0 and (v-a).max() < 2e-4,
              'Invalid independent/joint coverage for '+name)
        if name != 'static' and name not in actors:
            check(not any(x.any() for x in part.values()), 'Deleted layer survives: '+name)
        total += part['contribution']
        visible += v
        stats[name] = dict(independent_pixels=int((a > .15).sum()), visible_pixels=int((v > .15).sum()),
                           hidden_alpha_mass=float((a-v).clip(min=0).sum(dtype='d')))
    error = float(np.max(abs(total-view['rgb_linear'])))
    check(error < 1e-5 and np.max(visible-view['alpha']) < 1e-5, 'Layer closure failure')
    check(np.array_equal(np.rint(view['rgb_linear'].clip(0, 1)*255).astype('uint8'),
                         view['native_rgb']), 'Quantized joint RGB mismatch')
    return arrays, dict(closure_error=error, coverage=stats,
                        hashes={k: fingerprint(a) for k, a in arrays.items()})


def publish(folder, camera, view, actors, shadow, probe):
    arrays = geometry(view, actors)
    images = dict(candidate=view['rgb'], native=view['native_rgb'], control=view['control'])
    hashes = {k: fingerprint(a) for k, a in dict(arrays, **images, shadow=shadow).items()}
    files = {}
    result = dict(hashes=hashes, visibility=view['visibility'], stats=view['stats'])

    def archive(suffix, data):
        path = folder/(camera+'_'+suffix+'.npz')
        np.savez_compressed(path, **data)
        files[path.name] = sha(path)

    if probe:
        parts, result['layers'] = layers(view, actors)
        archive('layers', parts)
        images['static'] = np.rint(parts['static_rgb'].clip(0, 1)*255).astype('uint8')
    archive('geometry', arrays)
    for stage, pixels in images.items():
        path = folder/f'{camera}_{stage}.png'
        check(cv2.imwrite(str(path), pixels[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3]),
              'Image write failed')
        check(np.array_equal(cv2.imread(str(path))[:, :, ::-1], pixels), 'PNG replay mismatch')
        files[path.name] = sha(path)
    return files, result


def run(mode, output):
    from renderer import Renderer
    started = time.monotonic()
    cv2.setNumThreads(1)
    plan = load_inputs()
    keys, cameras = schedule(plan, mode)
    records = {r['key']: r for r in plan['records']}
    world = World(plan['source'])
    probe = mode == 'probe'
    refs = cpu_index() if probe else {}
    output.mkdir(parents=True, exist_ok=False)
    engine = Renderer('gpu')
    check(int(engine.road['timestamps'].max()) < 70, 'Future road data')
    receipts, signatures, layer_hashes, comparisons = {}, {}, {}, []
    closure = 0.
    for i, key in enumerate(keys):
        lookup = 'base' if key == 'base_restore' else key
        request = records[lookup]['request']
        q = world.compile(**request, cameras=cameras)
        frame = engine.render(**request, cameras=cameras, appearance=True, layers=probe)
        check(frame['checkpoint'] == SHA and frame['anchor_raw'] == 70 and
              frame['timestamp'] == q['timestamp'] and tuple(frame['views']) == cameras and
              set(frame['actors']) == set(q['roster'])-{'ego'}, 'Wrong world result: '+key)
        folder = output/key
        folder.mkdir()
        files, views = {}, {}
        for camera in cameras:
            view = frame['views'][camera]
            backend = engine.cache[CAMS.index(camera)][0]
            check(np.allclose(view['T_map_camera'], q['delta'] @ backend.T, rtol=0, atol=1e-8)
                  and np.array_equal(view['K'], backend.K), 'Camera desynchronization')
            check(camera == 'front' or not view['qwen_mask'].any(), 'Cross-camera donor')
            saved, meta = publish(folder, camera, view, frame['actors'], backend.last_shadow, probe)
            if probe:
                meta['cpu'] = compare_cpu(view, camera, lookup, refs)
                comparisons.append(meta['cpu'])
                layer_hashes[key+'/'+camera] = meta['layers']['hashes']
                closure = max(closure, meta['layers']['closure_error'])
            files.update(saved)
            views[camera] = meta
        if key == 'base_restore':
            check(views == read(output/'base/receipt.json')['views'], 'Base restore differs')
        receipt = dict(key=key, checkpoint=SHA, timestamp=q['timestamp'], anchor_raw=70,
                       plan_sha256=PLAN, request=request, cameras=cameras, files=files, views=views)
        save(folder/'receipt.json', receipt)
        receipts[key] = sha(folder/'receipt.json')
        signatures[key] = digest(views)
        del frame, view
        if probe or i % 10 == 0 or i+1 == len(keys):
            print(mode, i+1, len(keys), key, round(time.monotonic()-started, 1), flush=True)
    result = dict(mode=mode, checkpoint=SHA, anchor_raw=70, plan_sha256=PLAN, road_sha256=ROAD,
                  states=len(keys), keys=keys, cameras=cameras, frames=len(keys)*len(cameras),
                  trajectory_sha256=plan['trajectory_sha'], excluded_contacts=['a9_5'],
                  layer_count=len(layer_hashes)*len(PARTS), max_closure_error=closure,
                  layer_sha256=digest(layer_hashes) if probe else None, receipts=receipts,
                  digest=digest(signatures), owner_codes=dict(NAMES, static=0, background=255),
                  appearance='Offline raw070 fixed donors and pre-anchor road atlas',
                  optimizer_updates=0, elapsed_s=time.monotonic()-started)
    if probe:
        def pickup(key):
            return read(output/key/'receipt.json')['views']['front']['layers']
        base, deleted = pickup('base'), pickup('delete_a9')
        for k in ('a20_alpha', 'a20_depth', 'a20_premul'):
            check(base['hashes'][k] == deleted['hashes'][k], 'A20 independent layer changed')
        uncovered = deleted['coverage']['a20']['visible_pixels'] - base['coverage']['a20']['visible_pixels']
        check(uncovered > 0, 'Removing A9 did not reveal A20')
        result.update(restored=True, a20_uncovered_pixels=uncovered, cpu_comparisons=len(comparisons),
                      cpu_max={k: max(row[k] for row in comparisons) for k in comparisons[0]
                               if k != 'reference_sha256'})
    save(output/'complete.json', result)
    return result


def main():
    if not __debug__:
        raise RuntimeError('Enable upstream assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=MODES)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run(args.mode, (ROOT/args.output).resolve())
    print(json.dumps({k: result[k] for k in ('mode', 'states', 'frames', 'digest')}))


if __name__ == '__main__':
    main()
