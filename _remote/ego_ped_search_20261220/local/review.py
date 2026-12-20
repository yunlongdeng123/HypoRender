"""CPU screening of 079 / 140 using the existing 960x640 Waymo FRONT preview export."""
import json
import hashlib
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3] / 'context/reference_actor_candidates/scenes'


def rays(camera, intrinsics, raw, u, v):
    fx, fy, cx, cy, *distortion = intrinsics
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    x, y = cv2.undistortPoints(np.array([[[2.0*u, 2.0*v]]]), K, np.array(distortion)).flatten()
    q = camera[raw, :3, :3] @ [1, -x, -y]
    return camera[raw, :3, 3], q / np.linalg.norm(q)


def estimate(scene, ref, static_pixels, moving_pixels):
    path = ROOT / scene / 'media.json'
    raw_data = path.read_bytes()
    d = json.loads(raw_data)
    frames = d['frames']
    cal = d['projection']['source_calibration']
    assert d['imageWH'] == [960, 640] and [cal['width'], cal['height']] == [1920, 1280]
    ego = np.array([t['ego_world'] for t in frames]).reshape(-1, 4, 4)
    cameras = np.array([t['camera_pose_world'] for t in frames]).reshape(-1, 4, 4)
    cameras = cameras @ np.array(cal['extrinsic']).reshape(4, 4)
    T = ego[ref].copy()
    x, y = T[:2, 0] / np.linalg.norm(T[:2, 0])
    T[:3, :3] = [[x, -y, 0], [y, x, 0], [0, 0, 1]]
    ego = np.linalg.inv(T) @ ego
    cameras = np.linalg.inv(T) @ cameras
    A, b = np.zeros((3, 3)), np.zeros(3)
    for row in static_pixels:
        o, q = rays(cameras, cal['intrinsic'], *row)
        M = np.eye(3) - np.outer(q, q)
        A += M
        b += M @ o
    point = np.linalg.solve(A, b)
    feet = []
    for row in moving_pixels:
        o, q = rays(cameras, cal['intrinsic'], *row)
        s = 10.0
        for _ in range(12):
            z = np.interp(s, ego[:, 0, 3], ego[:, 2, 3]) - .05
            p = o + q * ((z - o[2]) / q[2])
            assert ego[0, 0, 3] <= p[0] <= ego[-1, 0, 3]
            s = p[0]
        feet.append(dict(raw_uv=row, estimated_xyz_m=p.round(2).tolist()))
    at = [r[0] for r in static_pixels + moving_pixels] + [len(frames)-1]
    return dict(scene_key=d['scene_key'], context=scene, source_sha256=hashlib.sha256(raw_data).hexdigest(),
                measured_ego_origin_xy_m={i: ego[i, :2, 3].round(3).tolist() for i in sorted(set(at))},
                axis_reference_raw=ref, manually_selected_static_raw_uv=static_pixels,
                estimated_static_xyz_m=point.round(2).tolist(), manual_walking_feet=feet)


def main():
    a = estimate('16229547658178627464_380_000_400_000', 90,
                 [[69,471,374],[75,470,379],[78,472,395],[81,468,408],[85,465,430],[88,462,460],[90,462,481],[95,452,597]],
                 [[78,180,376],[81,150,387],[85,90,398],[88,24,416]])
    a['static_target'] = 'Approximate middle of one white stripe on near crosswalk'
    a['interpretation'] = 'Rightmost walker in group at image left appears to approach the near corner, not the ego lane. The four estimated footpoints remain well left of the ego trajectory.'
    b = estimate('4575389405178805994_4900_000_4920_000', 180,
                 [[171,718,444],[178,751,452],[187,781,462],[190,782,464],[196,800,464]], [])
    b['static_target'] = 'Estimated feet of waiting pedestrian at right, assumed stationary'
    b['interpretation'] = 'At the end of the sequence ego is still about 22 m short of the longitudinal station of this person. A crossing at this station alone would not create contact.'
    report = dict(frame='raw index, 10 Hz, 960x640 FRONT pixels', axes='Reference ego position and yaw, x forward, y left, z up',
                  measurements='Exported ego poses, FRONT image poses and calibration. Export includes vehicle boxes only.',
                  assumptions='Manual pixels. Multiray least-squares triangulation of presumed static features. Moving feet intersect assumed road height from interpolated ego z minus 0.05 m. No original pedestrian labels or collision claims.',
                  scenes=[a,b])
    Path(__file__).with_name('review.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
