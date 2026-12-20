"""Replay exactly the saved three BGR observations through StreetWorld's VAD parser."""
from pathlib import Path
import hashlib
import inspect
import json
import math
import os
import resource
import sys

import cv2
import numpy as np
import torch

from policy_launcher.uniad import dataparser as common
from policy_launcher.vad import dataparser

D = Path(__file__).resolve().parent
J = D.parent.parent
INPUT = D.parent/'inputs.json'
REAR = J/'uniad/rear.json'
ARMS = ('actual', 'native', 'clean', 'nine')
L2E = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., 1.8], [0., 0., 0., 1.]])
cv2.setNumThreads(1)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(obj, allow_nan=False, separators=(',', ':')) + '\n')
    temp.replace(path)


def signature():
    return {str(p.relative_to(J)): sha(p) for p in [
        INPUT, REAR, D/'views.py', D/'bridge.py', D/'cpu_stream.py', D/'run.sh',
        D/'official/vad/dataparser.py', D/'official/uniad/dataparser.py',
        D/'official/vad/vad_ext.py', D/'official/vad/loader.py',
        D/'VAD/projects/configs/VAD/VAD_base_stage_2.py',
    ]}


def setup(cpu):
    # Use the identical virtual LiDAR frame as scene065_cut_20261219/uniad/serve.py.
    common.LIDAR_TO_EGO_4X4 = L2E
    if cpu:
        # Do not change vendor files. Only drop the final device transfer.
        source = inspect.getsource(common.build_image_input)
        assert source.count('.cuda()') == 1
        copy = dict(vars(common))
        exec(compile(source.replace('.cuda()', ''), '<cpu-image-parser>', 'exec'), copy)
        dataparser.build_image_input = copy['build_image_input']


def replay():
    frames = json.loads(INPUT.read_text())['frames']
    assert [f['raw'] for f in frames] == list(range(0, 100, 5))
    assert np.all(np.abs(np.diff([f['timestamp_us'] for f in frames])-500000)<10000)
    return frames, np.linalg.inv(frames[0]['T_map_ego']), json.loads(REAR.read_text())['rear']


def prepare(f, arm, zero_inv, rear):
    assert arm in ARMS and (arm != 'nine' or f['raw'] <= 75)
    ego = np.asarray(f['T_map_ego'])
    rel = zero_inv @ ego
    yaw = math.atan2(rel[1, 0], rel[0, 0])
    v = f['speed']
    obs, params = {}, {}
    source = f['variants'][arm]
    combined = hashlib.sha256()
    for name in common.CAMERA_ORDER:
        key = name.lower()
        if name.startswith('FRONT'):
            entry = source['views'][key]
            p = (J/entry['path']).resolve()
            assert J in p.parents and sha(p) == entry['sha256']
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
            a, b = 1600/w, 900/h
            obs[name] = cv2.resize(im, (1600, 900))
            assert hashlib.sha256(obs[name]).hexdigest() == entry['bgr']
            combined.update(obs[name])
            rig = f['rig'][key]
            k = np.array([[a,0,.5*a-.5],[0,b,.5*b-.5],[0,0,1.]]) @ rig['K']
            e2c = np.linalg.inv(rig['T_map_camera']) @ ego
        else:
            obs[name] = np.zeros((900, 1600, 3), dtype=np.uint8)
            entry = rear['CAM_'+name]
            intr = entry['intrinsic']
            assert (intr['W'],intr['H']) == (800,450)
            k = np.array([[800/math.tan(intr['fovx']/2),0,2*intr['cx']],
                          [0,450/math.tan(intr['fovy']/2),2*intr['cy']],[0,0,1.]])
            e2c = np.array(entry['l2c']) @ np.linalg.inv(L2E)
        params[name] = dict(K=k,ego2camera=e2c)
    assert combined.hexdigest() == source['bgr']
    info = dict(ego_pos=[*rel[:2,3], 0.], ego_rot=[0.,0.,yaw], command=2,
                linear_acceleration=np.zeros(3), angular_velocity=[0.,0.,f['yaw_rate']],
                linear_velocity=np.array([math.cos(yaw)*v, math.sin(yaw)*v, 0.]),
                scene_token='scene065_L1_'+arm, cam_params=params)
    data = dataparser.parse_vad_obs(obs, info)
    meta = data['img_metas'][0][0]
    meta['can_bus'][-1] = math.degrees(yaw)
    assert np.isfinite(meta['can_bus']).all()
    assert np.allclose(meta['can_bus'][13:16], [v,0.,0.], atol=1e-5)
    assert tuple(data['img'].shape) == (1, 6, 3, 720, 1280)
    assert data['ego_fut_cmd'].flatten().tolist() == [0.,0.,1.]
    geometry = np.asarray(meta['lidar2img'])
    assert geometry.shape == (6,4,4) and np.isfinite(geometry).all()
    for i, name in enumerate(common.CAMERA_ORDER):
        a = params[name]
        expected = np.diag([.8,.8,1.]) @ a['K'] @ (a['ego2camera'] @ L2E)[:3]
        assert np.allclose(geometry[i,:3], expected, atol=.0005, rtol=1e-6)
    digest = hashlib.sha256()
    for i, plane in enumerate(data['img'][0]):
        chw = plane.detach().cpu().contiguous().numpy()
        assert np.isfinite(chw).all()
        if i >= 3:
            assert np.array_equal(chw[:,0,0], -dataparser.VAD_IMG_NORM_CFG['mean'])
            assert not np.any(np.ptp(chw,axis=(1,2)))
        digest.update(chw)
    receipt = dict(raw=f['raw'], timestamp_us=f['timestamp_us'], bgr=combined.hexdigest(),
                   image_sha256=digest.hexdigest(), rig_can_sha256=hashlib.sha256(
                       geometry.tobytes()+meta['can_bus'].tobytes()).hexdigest())
    return data, receipt


if __name__ == '__main__':
    setup(cpu=True)
    frames, zero, rear = replay()
    probes = [45,60,75,95]
    first = [prepare(frames[r//5],'actual',zero,rear)[1] for r in probes]
    print('VAD source and parser probe passed', probes)
    receipts = {}
    for arm in ARMS:
        receipts[arm] = [prepare(f,arm,zero,rear)[1] for f in frames
                         if arm != 'nine' or f['raw'] <= 75]
        for i, step in enumerate(receipts[arm]):
            assert step['rig_can_sha256'] == receipts['actual'][i]['rig_can_sha256']
    assert first == [receipts['actual'][r//5] for r in probes]
    counts = {arm:len(steps) for arm,steps in receipts.items()}
    assert counts == dict(actual=20,native=20,clean=20,nine=16)
    write_json(D/'input_check.json',dict(ok=True, signature=signature(), counts=counts, 
               camera_order=common.CAMERA_ORDER, shape=[1,6,3,720,1280], lidar_to_ego=L2E.tolist(),
               probes=probes, steps=receipts, forward_count=0, peak_rss_kib=resource.getrusage(0).ru_maxrss))
    print('VAD parser verified', counts)
