"""Step-zero and supervision guards for S1 scene 065 pedestrian 31."""
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = Path('/root/autodl-tmp/_wsjob/S1_front3_vehicle_box_only_20261210')
TRACK = 'hwjbzpqVKF5st6Cw21qCyg'
TRACKS = '../hugsim_alignment_20261206/data/physics/map_tracks.json.gz'
POSES = '../scene065_ped31_20261219/observations/poses.npz'
TRAIN = frozenset(r for r in range(199) if r % 5 != 4)
NAMES = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
CUBE = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
_active_root = OLD


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_bytes())


def _array(t):
    return np.asarray(t.detach().cpu().numpy() if hasattr(t, 'detach') else t)


def _rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


@lru_cache(maxsize=2)
def geometry(root):
    transform = np.loadtxt(root/'inputs/transform_matrix.txt')
    scale = np.linalg.norm(transform[:3, 0])
    require(np.allclose((transform[:3,:3]/scale).T @ (transform[:3,:3]/scale), np.eye(3)), 'invalid scene normalization')
    with gzip.open(root/TRACKS) as f:
        rows = json.load(f)['frames']
    require([x['raw'] for x in rows] == list(range(199)), 'physics timeline')
    with np.load(root/POSES, allow_pickle=False) as data:
        poses, present = data['T_source_actor'], data['present']
    frames = {}
    for raw in sorted(TRAIN):
        frame = rows[raw]
        boxes = {b['track_id']: b for b in frame['boxes'] if b['track_id'] == TRACK or b['type'] == 1}
        require(bool(present[raw]) == (TRACK in boxes), 'pedestrian presence')
        if TRACK in boxes:
            b = boxes[TRACK]
            require(np.allclose(poses[raw,:3,3], b['xyz'], rtol=0, atol=1e-7), 'pedestrian coordinates')
            b['rotation'] = poses[raw,:3,:3]
            require(b['track_index'] == 30 and b['type'] == 2, 'pedestrian identity')
        frames[raw] = (frame['timestamp_us'], boxes)
    return transform, scale, frames


def _center(frames, raw, box, exposure):
    xyz = np.array(box['xyz'])
    if abs(exposure) < 1e-6:
        return xyz
    # Interpolate only between available training measurements, extrapolating
    # briefly from the past at a track boundary. Never cross a long gap.
    key = box['track_id']
    for step in (1, 2, -1, -2):
        other = frames.get(raw + step)
        if other and key in other[1]:
            dt = (other[0] - frames[raw][0]) * 1e-6
            return xyz + (np.array(other[1][key]['xyz']) - xyz) * exposure / dt
    return xyz


def _hits(origin, rays, center, rot, half):
    o = (origin - center) @ rot
    d = rays @ rot
    inv = 1. / np.where(np.abs(d) > 1e-10, d, np.copysign(1e-10, d))
    a, b = (-half-o)*inv, (half-o)*inv
    start = np.maximum(np.minimum(a,b).max(1), 0.)
    end = np.maximum(a,b).min(1)
    return np.where(start <= end, start, np.inf)


def _project(raw, camera, root):
    require(raw in TRAIN and getattr(camera, 'raw', raw) == raw, 'training protection rejects holdout or mismatched raw')
    require(camera.camera_name in NAMES, 'unknown camera')
    trans, scale, frames = geometry(root)
    boxes = frames[raw][1]
    out = np.zeros((320,480), bool)
    if TRACK not in boxes:
        return out, 0, 0
    # Use the camera that actually enters S1. The historical front has a
    # different timestamp and extrinsics from PhysicalViews.CAM_FRONT.
    pose = _array(camera.world_view_transform).T.astype(np.float64) @ trans
    pose[:3] /= scale
    require(np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=2e-5), 'camera rotation')
    timestamp = float(camera.timestamp)
    exposure = (timestamp - (raw - 99) * .02) / .2
    require(np.isfinite(exposure) and abs(exposure) < .15, 'unexpected camera time')
    fx, fy, cx, cy = map(float, (camera.fx, camera.fy, camera.cx, camera.cy))
    ped = boxes[TRACK]
    center = np.array(ped['xyz'])  # Same raw-time actor pose as observations.
    rot = ped['rotation']
    half = np.array(ped['dimensions']) / 2 + [.16,.16,.09]
    corners = (center + (CUBE*half) @ rot.T) @ pose[:3,:3].T + pose[:3,3]
    if corners[:,2].max() <= 0:
        return out, 0, 0
    require(corners[:,2].min() > .05, 'pedestrian crosses camera near plane')
    pixels = corners[:,:2] / corners[:,2:] * [fx,fy] + [cx,cy]
    x0,y0 = np.maximum(np.floor(pixels.min(0)).astype(int), [0,0])
    x1,y1 = np.minimum(np.ceil(pixels.max(0)).astype(int), [480,320])
    if x0 >= x1 or y0 >= y1:
        return out, 0, 0
    y,x = np.mgrid[y0:y1, x0:x1].reshape(2,-1)
    origin = -pose[:3,:3].T @ pose[:3,3]
    rays = np.stack(((x+.5-cx)/fx, (y+.5-cy)/fy, np.ones_like(x)),1) @ pose[:3,:3]
    depth = _hits(origin, rays, center, rot, half)
    active = np.isfinite(depth)
    gross = int(active.sum())
    # Sparse depth and observed vehicle ownership supersede a pedestrian box.
    # 255 denotes unsupported pixels on side cameras, not a foreground car.
    z = getattr(camera, 'pts_depth', None)
    if z is not None:
        measured = _array(z).reshape(320,480)[y,x] / scale
        active &= ~((measured > 0) & (measured < depth - .12))
    labels = getattr(camera, 'objects', None)
    if labels is not None:
        values = _array(labels).reshape(320,480)[y,x]
        active &= ~((values > 0) & (values < 255))
    observed = gross - int(active.sum())
    # Include unlabeled nearer vehicles. Rays use optical z in meters.
    for b in boxes.values():
        if b['type'] != 1:
            continue
        c = _center(frames, raw, b, exposure)
        h = np.array(b['dimensions']) / 2
        relative = c - origin
        if (relative @ pose[2,:3] - np.linalg.norm(h) >= corners[:,2].max() or
                np.linalg.norm(np.cross(relative, center-origin)) >
                np.linalg.norm(center-origin)*np.linalg.norm(h) + np.linalg.norm(relative)*np.linalg.norm(half)):
            continue
        active &= ~(_hits(origin, rays, c, _rotation(b['yaw']), h) < depth - .05)
    out[y[active],x[active]] = True
    return out, gross, observed


def protect(raw, camera):
    """True means suppress old scene supervision, never insert a positive person label."""
    return _project(raw, camera, _active_root)[0]


def seed_mask(root):
    trans, scale, frames = geometry(root)
    selection = _read(root/'checks/native_selection.json')
    path = root/'checks/native_capture_mask.npz'
    require(digest(path) == selection['native_mask_sha256'], 'capture mask changed')
    with np.load(path, allow_pickle=False) as z:
        ids = np.flatnonzero(~z['remove']).astype(np.int64)
        xyz = z['xyz_model'][ids]
    require(_sha(ids) == selection['kept_lineage_i64_sha256'], 'vehicle filtering differs')
    road_count = int(selection['observed_road_before'])
    require(len(ids) == selection['total_after'] and 0 < road_count < len(ids), 'road suffix')
    centers = np.array([trans[:3,:3] @ boxes[TRACK]['xyz'] + trans[:3,3]
                        for _,boxes in frames.values() if TRACK in boxes])
    near = np.flatnonzero(((xyz >= centers.min(0) - 3*scale) &
                           (xyz <= centers.max(0) + 3*scale)).all(1))
    reject = np.zeros(len(ids), bool)
    strict = np.zeros(len(ids), bool)
    road_peak = 0.
    for _,boxes in frames.values():
        if TRACK not in boxes:
            continue
        ped = boxes[TRACK]
        center = trans[:3,:3] @ ped['xyz'] + trans[:3,3]
        rot = (trans[:3,:3] / scale) @ ped['rotation']
        half = np.array(ped['dimensions']) / 2
        margin = np.array([.16,.16,.09])
        radius = scale*np.linalg.norm(half+margin)
        require(radius <= 3*scale, 'pedestrian bounds')
        idx = near[np.linalg.norm(xyz[near]-center,axis=1) <= radius]
        q = (xyz[idx] - center) @ rot / scale
        # Ignore the ground contact band. Supplementary observed road rows
        # must never be silently reclassified if this contract changes.
        body = q[:,2] > -half[2] + .12
        road = (idx >= len(ids)-road_count) & (np.abs(q) <= half+margin).all(1)
        road_peak = max(road_peak, float((q[road,2]+half[2]).max(initial=0)))
        strict[idx] |= body & (np.abs(q) <= half).all(1)
        reject[idx] |= body & (np.abs(q) <= half+margin).all(1)
    require(road_peak <= .35, 'elevated road seeds overlap pedestrian')
    road_overlap = int(reject[-road_count:].sum())
    reject[-road_count:] = False
    strict[-road_count:] = False
    stats = dict(before=len(ids), removed=int(reject.sum()), strict=int(strict.sum()),
                 after=int((~reject).sum()), observed_road_retained=road_count,
                 contact_road_rows_preserved=road_overlap, road_peak_m=round(road_peak,5),
                 train_boxes=sum(TRACK in boxes for _,boxes in frames.values()),
                 contact_m=.12, padding_m=[.16,.16,.09],
                 remove_sha256=_sha(reject), kept_lineage_sha256=_sha(ids[~reject]))
    return xyz, ids, reject, stats


def verify(root):
    global _active_root
    root = Path(root).resolve()
    receipt = _read(HERE/'gate.json')
    require(receipt['status'] == 'PASS_CPU_INPUTS' and root == Path(receipt['root']), 'wrong source/gate')
    for name, expected in receipt['sha256'].items():
        p = HERE/name[1:] if name.startswith('@') else root/name
        require(digest(p) == expected, 'input changed: '+name)
    geometry.cache_clear()
    _, _, _, stats = seed_mask(root)
    require(stats == receipt['static'], 'step-zero selection changed')
    _active_root = root
    return dict(status='TRAIN_ONLY_INPUTS_VERIFIED', gate_sha256=digest(HERE/'gate.json'),
                train_raws=len(TRAIN), holdout_raws=199-len(TRAIN), static=stats)


def clean_static(static, root):
    """Fresh model only, after apply_capture_mask and before FullRenderer."""
    import torch
    root = Path(root).resolve()
    receipt = _read(HERE/'gate.json')
    require(root == _active_root and root == Path(receipt['root']), 'wrong root')
    xyz, ids, reject, stats = seed_mask(root)
    require(stats == receipt['static'] and not static.optimizer.state and static.surgery is None,
            'fresh, vehicle-filtered static state required')
    coords = _array(static.get_xyz)
    require(coords.shape == xyz.shape and np.allclose(coords,xyz,atol=1e-6,rtol=0), 'step-zero coordinates')
    for attr in ('research_uid','_sgcm_lineage_ids'):
        require(np.array_equal(_array(getattr(static,attr)), ids), 'step-zero lineage')
    with torch.no_grad():
        if reject.any():
            static.prune_points(torch.as_tensor(reject,device=static.get_xyz.device))
    for attr in ('research_uid','_sgcm_lineage_ids'):
        require(np.array_equal(_array(getattr(static,attr)), ids[~reject]), 'pruned lineage')
    require(not static.optimizer.state and np.array_equal(_array(static.get_xyz),coords[~reject]), 'pruning changed survivors')
    return dict(status='PED31_STATIC_CLEANED', optimizer_updates=0, **stats)
