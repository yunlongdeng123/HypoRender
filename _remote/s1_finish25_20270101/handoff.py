"""Non-destructive conditioning for a deletion or lateral edit, from render layers only.

python -IBu handoff.py EDIT_DIR OUTPUT_DIR [--verify]

The unmodified rendered RGB and [target, static, alpha, z_m] stay in EDIT_DIR.
Each lightweight sidecar addresses the same top-left [::2, ::2] samples.
The confidence is an uncalibrated geometry proxy, not an appearance score.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import cv2
import numpy as np


SHAPE = (320, 480)
OPS = ('delete', 'left', 'right')
FIELDS = ('repair', 'protect', 'exposed', 'foreground', 'low_mass', 'inside')
POLICY = dict(source_min=.50, dynamic_min=.05, support_min=.80, inset_m=.10, guard_cells=1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f'Hash mismatch {path}')
    return data


def relative(row):
    a, i, c = row['actor'], row['raw'], row['camera']
    if not (re.fullmatch(r'a[0-9]+', a) and 0 <= i < 199 and
            c in ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')):
        raise ValueError('Unexpected edit key')
    return Path(a) / f'{i:03}_{c}'


def read_edit(source, row, op):
    if op not in ('identity', *OPS):
        raise ValueError('Invalid operation')
    entry = row['ops'][op]
    folder = Path(source) / relative(row)
    raw = checked(folder / (op + '.bin'), entry['bin'])
    g = np.frombuffer(raw, '<f2').reshape(4, *SHAPE).astype('f')
    if (not np.isfinite(g).all() or g[:3].min() < -.001 or g[:3].max() > 1.002
            or (g[0] + g[1] - g[2]).max() > .002 or (op == 'delete' and g[0].any())):
        raise ValueError('Invalid geometric layers')
    png = checked(folder / (op + '.png'), entry['png'])
    bgr = cv2.imdecode(np.frombuffer(png, 'u1'), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (640, 960, 3):
        raise ValueError('Invalid edit raster')
    return bgr[:, :, ::-1].copy(), g


def source_volume(box, visible):
    """Z interval of the model's original oriented box. K is on the geometry grid."""
    center, axes, half, K = (np.asarray(box[name], 'd')
                             for name in ('center_m', 'axes', 'half_m', 'K'))
    if (K.shape != (3, 3) or axes.shape != (3, 3) or center.shape != (3,)
            or half.shape != (3,) or not np.all(half > 0)
            or not all(np.isfinite(x).all() for x in (center, axes, half, K))):
        raise ValueError('Invalid camera-space box')
    y, x = np.nonzero(visible)
    rays = np.stack([x, y, np.ones_like(x)], axis=1) @ np.linalg.inv(K).T @ axes
    origin = -center @ axes
    parallel = np.abs(rays) < 1e-10
    denom = np.where(parallel, 1., rays)
    a, b = (-half - origin) / denom, (half - origin) / denom
    lo = np.maximum(0., np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1))
    hi = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
    valid = (hi >= lo) & ~(parallel & (np.abs(origin) > half)).any(axis=1)
    near = np.full(visible.shape, np.inf, 'f')
    far = np.full(visible.shape, -np.inf, 'f')
    pts = (y[valid], x[valid])
    near[pts], far[pts] = lo[valid], hi[valid]
    return near, far


def masks(identity, deleted, edited, box):
    """No colors, sensor returns, reference masks or evaluation regions enter this call."""
    p = POLICY
    visible = identity[0] >= p['source_min']
    near, far = source_volume(box, visible)
    # Protect an arriving target and other actors in either layer. A nearer
    # opaque surface can also be a valid non-target occluder.
    foreground = np.zeros_like(visible)
    for g in (edited, deleted):
        own, static, alpha, z = g
        dynamic = np.maximum(own, alpha - static) >= p['dynamic_min']
        nearer = (np.isfinite(near) & (alpha >= p['support_min']) &
                  (z > .1) & (z < near - p['inset_m']))
        foreground |= dynamic | nearer
    # 2x RGB samples per side share one geometry sample. Reserve a one-cell
    # safety band around the protected foreground before nearest expansion.
    foreground = cv2.dilate(foreground.astype('u1'), np.ones((3, 3), 'u1'),
                             iterations=p['guard_cells']).astype(bool)
    exposed = visible & ~foreground
    mass = np.minimum(deleted[1], edited[1]).clip(0., 1.)
    z = deleted[3]
    low_mass = exposed & ((mass < p['support_min']) | (z <= .1))
    # A dense surface in the old vehicle volume is suspect even at high alpha.
    inside = (exposed & (deleted[2] >= .5) &
              (z > near + p['inset_m']) & (z < far - p['inset_m']))
    repair = low_mass | inside
    confidence = np.where(inside | (z <= .1), 0., mass).astype('<f2')
    return dict(exposed=exposed, foreground=foreground, repair=repair, protect=~repair,
                inside=inside, low_mass=low_mass, confidence=confidence)


def image_mask(packet):
    return packet['repair'].repeat(2, axis=0).repeat(2, axis=1)


def condition(packet, mode):
    """Identical external mask for both arms. Only the pixels supplied inside it differ."""
    if mode not in ('keep', 'hole'):
        raise ValueError('Choose keep or hole')
    rgb = packet['rgb'].copy()
    if mode == 'hole':
        rgb[image_mask(packet)] = 0
    return rgb


def composite(packet, prediction):
    """Write back strictly inside the repair mask. Never mutate the raw edit."""
    rgb = packet['rgb']
    if prediction.shape != rgb.shape or prediction.dtype != rgb.dtype:
        raise ValueError('Prediction must match the native RGB shape and type')
    return np.where(image_mask(packet)[:, :, None], prediction, rgb)


def load_packet(source, output, row, op):
    """Return the source RGB, the four unmodified geometry planes and the sidecar."""
    if op not in OPS:
        raise ValueError('No repair on an unedited view')
    rgb, geometry = read_edit(source, row, op)
    key = (relative(row) / (op + '.npz')).as_posix()
    index = json.loads((Path(output) / 'manifest.json').read_bytes())
    rec = index['files'][key]
    if any(rec[k] != row['ops'][op][k] for k in ('png', 'bin')):
        raise ValueError('Inconsistent edit parent')
    data = checked(Path(output) / key, rec['sha256'])
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        return dict(rgb=rgb, geometry=geometry, **dict(f))


def publish(path, data, verify):
    if verify or path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Existing file differs {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def export(source, output, verify=False):
    """Recompute and verify byte-for-byte with --verify. No post-edit optimizer writes."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Use a separate output directory')
    evidence = (source / 'manifest.json').read_bytes()
    doc = json.loads(evidence)
    if (doc['status'] != 'PASS' or (doc['model'],doc['step']) not in (('F25',25000),('V10',10000)) or doc['optimizer_updates'] != 0
            or not doc['rows'] or len({relative(r) for r in doc['rows']}) != len(doc['rows'])):
        raise ValueError('Unverified, duplicate or incomplete inputs')
    if not verify:
        output.mkdir(exist_ok=True, parents=True)
    files = {}
    totals = {op: {k: 0 for k in FIELDS} for op in OPS}
    for row in doc['rows']:
        if min(shutil.disk_usage(path).free for path in ('/', source, output)) < 10_010_000_000:
            raise OSError('Insufficient handoff space')
        _, identity = read_edit(source, row, 'identity')
        box = row['ops']['identity']['camera_box']
        _, deleted = read_edit(source, row, 'delete')
        for op in OPS:
            g = deleted if op == 'delete' else read_edit(source, row, op)[1]
            fields = masks(identity, deleted, g, box)
            buf = io.BytesIO()
            np.savez_compressed(buf, **fields)
            data = buf.getvalue()
            key = (relative(row) / (op + '.npz')).as_posix()
            publish(output / key, data, verify)
            counts = {name: int(fields[name].sum()) for name in FIELDS}
            files[key] = dict(sha256=digest(data), counts=counts, png=row['ops'][op]['png'],
                              bin=row['ops'][op]['bin'])
            for k in FIELDS:
                totals[op][k] += counts[k]
    index = dict(model=doc['model'], checkpoint=doc['checkpoint'], step=doc['step'],
                 source_manifest=digest(evidence), script=digest(Path(__file__).read_bytes()),
                 policy=POLICY, rgb_grid=[960, 640], grid=[480, 320], sample='[::2,::2]',
                 expansion='nearest 2x2', views=len(doc['rows']), count_unit='geometry sample',
                 files=files, totals=totals)
    data = (json.dumps(index, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    publish(output / 'manifest.json', data, verify)
    return index


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    result = export(args.source, args.output, args.verify)
    print('HANDOFF_VERIFIED' if args.verify else 'HANDOFF_READY', len(result['files']),
          result['totals'], digest((args.output / 'manifest.json').read_bytes()))
