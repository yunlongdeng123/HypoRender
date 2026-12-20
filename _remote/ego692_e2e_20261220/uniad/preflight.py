"""Record CPU-only verification of Stage 2, sensor packets and plan coordinates."""
from importlib.metadata import version
import json
import sys
from pathlib import Path
import numpy as np
import adapter as a

a.bootstrap()
sys.path.insert(0, str(a.HERE.parent))
from observation import load
from policy_launcher.uniad.dataparser import CAMERA_ORDER, LIDAR_TO_EGO_4X4
from scipy.spatial.transform import Rotation

data_dir = a.HERE.parent / 'full'
records = []
for raw in [70, 80, 90, 96]:
    image, info = load(raw, data_dir)
    data = a.parse(image, info, 'cpu')
    m = data['img_metas'][0][0]
    assert data['timestamp'] == info['relative_timestamp']
    assert data['command'][0].item() == 2
    assert tuple(data['l2g_t'].shape) == (3,) and tuple(data['l2g_r_mat'].shape) == (3,3)
    world = np.eye(4)
    world[:3,:3] = Rotation.from_euler('XYZ', info['ego_rot']).as_matrix()
    world[:3,3] = info['ego_pos']
    lidar = world @ LIDAR_TO_EGO_4X4
    np.testing.assert_allclose(data['l2g_t'].numpy(), lidar[:3,3], rtol=0, atol=1e-5)
    np.testing.assert_allclose(data['l2g_r_mat'].numpy(), lidar[:3,:3].T, rtol=0, atol=1e-6)
    errors = []
    for j, cam in enumerate(CAMERA_ORDER):
        v = info['cam_params'][cam]
        p = np.array([12., 0., 0., 1.])
        expected = v['K'] @ (v['ego2camera'] @ p)[:3]
        actual = m['lidar2img'][j] @ np.linalg.solve(LIDAR_TO_EGO_4X4.astype(float), p)
        errors.append(float(np.max(np.abs((actual/actual[2])[:2] - (expected/expected[2])[:2]))))
        tensor = data['img'][0,j].numpy()
        np.testing.assert_allclose(tensor[:,::35,::59].transpose(1,2,0),
            image[cam][::35,::59] - np.array([103.530,116.280,123.675]), atol=2e-5)
        assert bool(image[cam].any()) == (j < 3)
    assert max(errors) < 0.05
    records.append(dict(raw=raw, max_projection_error_px=max(errors), shape=list(data['img'].shape),
                        packet_sha256=a.digest(data_dir / ('raw%03d.json'%raw))))
    del tensor, data, image
p = np.zeros((6,2),np.float32)
p[1,1], p[2,0] = 1, 1
out = a.trajectory(p) - a.ORIGIN_XY
assert np.max(np.abs(out[0])) < 1e-7 and out[1,0] > .999 and out[2,1] < -.999
assert a.digest(a.WEIGHT) == a.SHA
receipt = dict(launcher='fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95',
               model='5fb279e39912a5ac7f58e00d56b065cadcd0a749', version='UniAD Stage 2 v1.0.1',
               checkpoint_sha256=a.SHA, checkpoint_bytes=a.WEIGHT.stat().st_size,
               checkpoint_cloud=str(a.WEIGHT.resolve()), parser='StreetWorld RGB direct, CPU allocation',
               packages={name:version(name) for name in ('torch','mmcv-full','mmdet','mmsegmentation')},
               python=sys.version.split()[0], mmdet3d='1.0.0rc6 (mmcv patch-level admission)',
               poses='signed temporal delta with BEV cache synchronization',
               camera_order=CAMERA_ORDER, black_rear=CAMERA_ORDER[-3:],
               raw_origin_xy=a.ORIGIN_XY, unit_LiDAR_plan_to_FL=out[:3].tolist(),
               source_sha256=a.PINS, packets=records, adapter_sha256=a.digest(a.HERE / 'adapter.py'))
(a.HERE / 'preflight.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
print('OK', len(records), max(r['max_projection_error_px'] for r in records))
