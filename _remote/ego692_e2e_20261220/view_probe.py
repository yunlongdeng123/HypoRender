"""Offline 692 geometry support audit. No RGB fill, depth interpolation or policy calls."""
from itertools import product
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from lidar692 import CAMERAS, H, W, OPT, SOURCE, apply, pose, records, require, sha
from visibility import ANCHORS, TARGET

ROOT = Path(__file__).resolve().parent
DEPTH = ROOT/'lidar_sparse'
MODES = {'identity': 0., 'right_025': .25}


def project(xyz, k):
    require((xyz[:, 2] > 0).all(), 'depth behind camera')
    q = xyz @ k.T
    return q[:, :2] / q[:, 2:]


def acceptance(c, k):
    # The 1600 x 900 full/ canvas includes padding with no sensor coverage.
    fx, fy, cx, cy, *dist = c.intrinsic
    native = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    x, y = cv2.initUndistortRectifyMap(native, np.array(dist), None, k, (W, H), cv2.CV_32FC1)
    return (x >= 0) & (x <= c.width-1) & (y >= 0) & (y <= c.height-1)


def sparse(raw, name, info, k):
    path = DEPTH/f'{raw:03d}_{name}.npz'
    require(sha(path) == info['sha256'], 'sparse depth digest')
    with np.load(path, allow_pickle=False) as f:
        uvz = np.column_stack([f[key] for key in ('u', 'v', 'z')]).astype(float)
    require(np.isfinite(uvz).all() and len(uvz) == info['valid_pixels'], 'depth shape')
    uv = uvz[:, :2]
    z = uvz[:, 2:]
    xyz = (np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T)*z
    return uv, xyz


def zbuffer(uv, xyz, valid):
    x, y = np.floor(uv + .5).astype(int).T
    loc = np.nonzero((x >= 0) & (x < W) & (y >= 0) & (y < H))[0]
    loc = loc[valid[y[loc], x[loc]]]
    address = y[loc]*W+x[loc]
    order = np.lexsort((xyz[loc, 2], address))
    choose = order[np.r_[True, np.diff(address[order]) != 0]]
    return loc[choose], address[choose]


def percent(a, b):
    return round(100*int(a)/int(b), 6)


def displacement(d):
    return np.percentile(d, [50, 95]).round(5).tolist() if len(d) else None


def measure(raw, frame, views, packet, name, info, c, box):
    camera = packet['state']['cam_params'][name]
    k = np.asarray(camera['K'])
    e = np.asarray(camera['ego2camera'])
    sensor = views[c.name]
    decision = max(views.values(), key=lambda im: im.pose_timestamp)
    world_to_view = OPT @ np.linalg.inv(pose(c.extrinsic)) @ np.linalg.inv(pose(sensor.pose))
    np.testing.assert_allclose(world_to_view @ pose(decision.pose), e, rtol=0, atol=1.e-7)
    require(abs(decision.pose_timestamp-sensor.pose_timestamp-packet['age_s'][name]) < 1.e-7,
            'camera timing')
    require(packet['rgb'][name] == info['rgb_sha256'], 'source RGB mismatch')
    valid = acceptance(c, k)
    uv, xyz = sparse(raw, name, info, k)
    original_count = len(xyz)
    good = valid[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    uv, xyz = uv[good], xyz[good]
    # Train-692's associated label is FRONT only. Test support inside the 3D box
    # independently of falls inside its projected extent (which includes background).
    if name == 'FRONT':
        box_to_scan = np.eye(4)
        box_to_scan[:3, :3] = Rotation.from_euler('z', box.heading).as_matrix()
        box_to_scan[:3, 3] = [box.center_x, box.center_y, box.center_z]
        box_to_view = world_to_view @ pose(frame.pose) @ box_to_scan
        half = np.array([box.length, box.width, box.height]) / 2
        corners = apply(box_to_view, np.array(list(product([-1, 1], repeat=3))) * half)
        inside = (abs(apply(np.linalg.inv(box_to_view), xyz)) <= half).all(axis=1)
    row = dict(raw=raw, camera=name, source_hits=original_count,
               border_rejections=int((~good).sum()), sensor_pixels=int(valid.sum()),
               age_ms=packet['age_s'][name]*1000, modes={})
    for label, right in MODES.items():
        # Positive lateral vehicle axis is left. Moving all camera centers right
        # by a common world vector adds the opposite displacement to the points.
        delta = e[:3, :3] @ np.array([0., right, 0.])
        target = xyz + delta
        moved = project(target, k)
        keep, ids = zbuffer(moved, target, valid)
        d = np.linalg.norm(moved - uv, axis=1)
        m = dict(hits=len(ids), canvas_pct=percent(len(ids), W*H),
                 sensor_pct=percent(len(ids), valid.sum()),
                 disparity_px_p50_p95=displacement(d[keep]))
        if not right:
            require(len(ids) == len(xyz) and d.max() < 1.e-8, 'identity mismatch')
            m['max_identity_error_px'] = float(d.max())
        if name == 'FRONT':
            hull = cv2.convexHull(np.rint(project(corners+delta, k)).astype(np.int32))
            mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillConvexPoly(mask, hull, 1)
            require((mask & ~valid).sum() == 0, 'pedestrian ROI outside sensor')
            in_roi = mask.ravel()[ids].astype(bool)
            ped = keep[in_roi & inside[keep]]
            require(len(ped) > 0, 'no pedestrian hits')
            m['pedestrian'] = dict(roi_pixels=int(mask.sum()), roi_hits=int(in_roi.sum()),
                                   roi_pct=percent(in_roi.sum(), mask.sum()), in_box_hits=len(ped),
                                   in_box_pct=percent(len(ped), mask.sum()),
                                   in_box_disparity_px_p50_p95=displacement(d[ped]),
                                   median_signed_dx_px=round(float(np.median((moved-uv)[ped, 0])), 5))
        row['modes'][label] = m
    return row


def main():
    cv2.setNumThreads(1)
    source = DEPTH/'summary.json'
    meta = json.loads(source.read_bytes())
    require(meta['source_sha256'] == SOURCE and meta['dimensions'] == [W, H], 'source')
    rows = []
    for raw, frame in records(ROOT/'scene.tfrecord', ANCHORS):
        stem = f'raw{raw:03d}'
        packet = json.loads((ROOT/'full'/f'{stem}.json').read_bytes())
        require(packet['source'] == SOURCE and packet['projection'] == 'full-height-v2'
                and packet['raw'] == raw, 'packet')
        obj, = [o for o in frame.laser_labels if o.id == TARGET and o.type == 2]
        linked = [g.name for g in frame.camera_labels for lab in g.labels
                  if lab.type == 2 and lab.association.laser_object_id == TARGET]
        require(linked == [1] and obj.most_visible_camera_name == 'FRONT'
                and obj.HasField('camera_synced_box'), 'linked label')
        views = {i.name: i for i in frame.images if i.name in CAMERAS}
        cams = {c.name: c for c in frame.context.camera_calibrations if c.name in CAMERAS}
        for i, name in CAMERAS.items():
            rows.append(measure(raw, frame, views, packet, name, meta['samples'][stem][name],
                                cams[i], obj.camera_synced_box))
    require(len(rows) == 12, 'probe count')
    summary = {}
    for label in MODES:
        m = [r['modes'][label] for r in rows]
        p = [item['pedestrian'] for item in m if 'pedestrian' in item]
        summary[label] = dict(
            canvas_pct=percent(sum(i['hits'] for i in m), W*H*len(rows)),
            sensor_pct=percent(sum(i['hits'] for i in m), sum(r['sensor_pixels'] for r in rows)),
            roi_pct=percent(sum(i['roi_hits'] for i in p), sum(i['roi_pixels'] for i in p)),
            in_box_pct=percent(sum(i['in_box_hits'] for i in p), sum(i['roi_pixels'] for i in p)),
            in_box_hits=[i['in_box_hits'] for i in p],
            median_signed_dx_px=[i['median_signed_dx_px'] for i in p])
    report = dict(scene=meta['scene'], target=TARGET, frames=list(ANCHORS), right_m=MODES,
                  sha256=dict(source=SOURCE, lidar_summary=sha(source), script=sha(Path(__file__))),
                  dimensions=[W,H], max_identity_error_px=max(
                      r['modes']['identity']['max_identity_error_px'] for r in rows),
                  method='Same camera sparse returns only. Per-camera exposure poses, fixed rotation, '
                         'translation in decision ego coordinates. Nearest positive z per target pixel. '
                         'Sensor excludes invalid rectification borders. FRONT ROI is projected hull '
                         'of synchronized 3D box. in_box requires both ROI and source 3D inclusion. '
                         'Percentages use summed hit counts divided by summed pixel counts.',
                  limitations='No filling, cross-camera fusion or visibility ground truth. '
                              'Line-specific depth is lifted at each camera exposure pose. '
                              'Motion, rounding and mixed returns affect box membership. '
                              'A box hit does not establish object identity. Target RGB unobserved.',
                  summary=summary, samples=rows)
    print(json.dumps(summary), report['max_identity_error_px'])
    (ROOT/'gpu'/'view_probe.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
