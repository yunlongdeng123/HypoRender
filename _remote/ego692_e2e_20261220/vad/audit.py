"""Recheck input projections and decoder of the stored CPU engineering probe."""
import hashlib
from pathlib import Path
import sys, json
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE/'vendor')]
import adapter, observation
from policy_launcher.uniad.dataparser import LIDAR_TO_EGO_4X4 as lidar, CAMERA_ORDER
from policy_launcher.vad.native_agent import _decode_traj_from_pts_bbox
import torch
from scipy.spatial.transform import Rotation

def audit():
    cv2.setNumThreads(1)
    sha = adapter.sha
    case = json.loads((HERE/'70.json').read_text())
    assert case['adapter']==sha(HERE/'adapter.py')
    assert case['loader']==sha(HERE.parent/'observation.py')
    src = (HERE.parent/'policy.py').read_bytes()
    captured = '81cbe0146650d5cc494f51d6c6ef0290279c941a20f9be1a63d4e0ae0297d956'
    end = '106cbb603a497d42c7b13d38afba54cd6a414f3cb10738fcfbf0a702b51c745a'
    assert case['script']==end
    if hashlib.sha256(src).hexdigest()==end:
        assert hashlib.sha256(src.replace(b",'sparsedrive'",b"")).hexdigest()==captured
    assert tuple(case['offset'])==adapter.ORIGIN_XY
    parse = adapter.parser('cpu')
    rows=[]
    last_stamp = None
    last_pos = None
    for step in case['steps']:
        raw = step['raw']
        meta = HERE.parent/'full'/('raw%03d.json'%raw)
        assert sha(meta)==step['packet']
        images,info=observation.load(raw,meta.parent)
        parsed=parse(images,info)
        assert tuple(parsed['img'].shape)==(1,6,3,720,1280)
        assert parsed['ego_fut_cmd'].flatten().tolist()==[0.,0.,1.]
        item = parsed['img_metas'][0][0]
        can = item['can_bus']
        np.testing.assert_allclose(can[:3],info['ego_pos'])
        dt=None if last_stamp is None else info['timestamp']-last_stamp
        displacement=None if last_pos is None else np.linalg.norm(can[:2]-last_pos)
        if dt is not None:
            assert abs(dt-.5)<.005 and 0<displacement<4
        last_pos = can[:2].copy()
        last_stamp = info['timestamp']
        r=Rotation.from_euler('XYZ',info['ego_rot']).as_matrix()
        np.testing.assert_allclose(can[13:16],r.T@info['linear_velocity'],atol=1e-5)
        err=[]
        heading={}
        for i,camera in enumerate(CAMERA_ORDER):
            cal=info['cam_params'][camera]
            axis=np.linalg.inv(cal['ego2camera'].astype(float))[:3,2]
            heading[camera]=np.degrees(np.arctan2(axis[1],axis[0]))
            # Three visible rays per camera, expressed in different coordinates.
            rays=np.array([[0.,0.,10.,1.],[1.,1.,7.,1.],[-2.,-1.,8.,1.]])
            native=rays[:,:3]@cal['K'].T
            coords=rays@np.linalg.inv(cal['ego2camera'].astype(float)).T@np.linalg.inv(lidar.astype(float)).T
            projected=coords@item['lidar2img'][i].T
            np.testing.assert_array_less(0,projected[:,2])
            err.append(abs(.8*native[:,:2]/native[:,2:3]-projected[:,:2]/projected[:,2:3]).max())
        assert max(err)<.002
        assert abs(heading['FRONT'])<1
        assert 40<heading['FRONT_LEFT']<50 and -50<heading['FRONT_RIGHT']<-40
        xy=np.asarray(step['xy'])
        np.testing.assert_allclose(xy+case['offset'],step['native'],atol=1e-10)
        rows.append(dict(raw=raw,can_speed_mps=float(np.linalg.norm(can[13:15])),
                         dt_s=dt,odometry_delta_m=displacement,headings_deg=heading,
                         ray_error_px=max(err),plan_half_second_speed_mps=float(2*np.linalg.norm(xy[0])),
                         forward_3s_m=xy[-1,0],can_yaw_deg=can[-1]))
        del parsed,item,images
    # Synthetic per-step +2 m forward and +0.25 m left in ego coordinates.
    basis=lidar[:2,:2].astype(float)
    inc=np.linalg.solve(basis,[2.,.25])
    preds=torch.zeros((3,6,2))
    preds[2]=torch.tensor(inc,dtype=torch.float32)
    native=_decode_traj_from_pts_bbox(dict(ego_fut_preds=preds,ego_fut_cmd=torch.tensor([0,0,1])))
    delta=abs(native-adapter.ORIGIN_XY-np.arange(1,7)[:,None]*[2.,.25]).max()
    assert delta<1e-5
    return dict(sha256=sha(HERE/'70.json'),frames=rows,decoder_synthetic_max_error_m=delta,
                policy_sha_seen_during_execution=captured,policy_sha_at_finish=case['script'],
                policy_change='only appended sparsedrive to CLI choices',
                status='fail_trajectory_plausibility',checkpoint_sha=adapter.WEIGHT_SHA,
                rgb_order='RGB',slot_order=CAMERA_ORDER,calibration='sensor packets, analytical rays',
                neural_forwards_in_audit=0)

if __name__=='__main__':
    print(json.dumps(audit(),indent=2,allow_nan=False))
