"""Offline-only check of SparseDrive-S crop and projections, independent from policy.py."""
from pathlib import Path
import ast, hashlib, json
import numpy as np
from adapter import ROOT, LAUNCHER, check_sources


def audit():
    check_sources()
    p=LAUNCHER/'policy_launcher/sparsedrive/dataparser.py'
    # Read static calibration values from the pinned parser without importing Torch.
    assignments={a.targets[0].id:a.value for a in ast.parse(p.read_text()).body if isinstance(a,ast.Assign)}
    l2e=np.float32(ast.literal_eval(assignments['FIXED_LIDAR_TOP_TO_EGO'].args[0]))
    scale=ast.literal_eval(assignments['RESIZE'])
    crop=np.asarray(ast.literal_eval(assignments['CROP'].args[0]))
    h,w=ast.literal_eval(assignments['FINAL_HW'])
    common=json.loads((ROOT.parent/'calibration.json').read_text())
    bounds=json.loads((ROOT.parent/'stp3/fov.json').read_text())
    assert common['source_sha256']==bounds['source_sha256']
    assert common['target']==bounds['id']
    # Earlier report records rectified bounds at its own scale. Undo that affine map.
    corners=np.array([v['bounds_px'] for v in bounds['rows']]).reshape(-1,2,2)
    full=(corners+[.5,.5+bounds['crop_top']])/bounds['scale']-.5
    rect=(full+.5)*scale-.5-crop[:2]
    left=rect[:,0].min(axis=1)
    right=([w-1,h-1]-rect[:,1]).min(axis=1)
    inside=np.minimum(left,right)
    y=rect[:,1,1]-rect[:,0,1]
    err=[]
    gap=[]
    # Independently verify this model's 1.24523 m virtual LiDAR, different from UniAD's.
    for rec in common['per_frame']:
        packet=json.loads((ROOT.parent/'full'/('raw%03d.json'%rec['raw'])).read_text())
        assert packet['source']==common['source_sha256'] and packet['projection']==common['packet']
        cam=packet['state']['cam_params']['FRONT']
        K=np.float32(cam['K'])
        e=np.float32(cam['ego2camera'])
        uv=np.array(rec['FRONT']['projected_uv'])
        xyz=np.r_[np.linalg.solve(K,np.r_[uv,1.])*10.,1.]
        v=np.linalg.solve(e@l2e,xyz)
        k4=np.eye(4,dtype='f')
        k4[:3,:3]=K
        a=np.eye(4,dtype='f')
        a[:2,:2]*=scale
        a[:2,2]=-crop[:2]
        q=a@k4@e@l2e@v.astype('f')
        raster=(uv+.5)*scale-.5-crop[:2]
        err.append(np.linalg.norm(raster-q[:2]/q[2]))
        gap.append(np.linalg.norm(np.array(rec['FRONT']['box_uv'])-uv)*scale)
    assert len(gap)==len(inside)==35 and inside.min()>0 and max(err)<.40
    return dict(method='offline affine crop + analytical projection, ray depth 10m',
        target=common['target'],resolution_wh=[w,h],scale=scale,crop_xyxy=crop.tolist(),
        lidar_height_m=float(l2e[2,3]),front_boxes=len(inside),inside=int((inside>=0).sum()),
        min_margin_px=float(inside.min()),min_height_px=float(y.min()),max_height_px=float(y.max()),
        max_resampling_shift_px=float(max(err)),median_projected_center_gap_px=float(np.median(gap)),
        evidence_sha256={name:hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()
                         for name in ('calibration.json','stp3/fov.json')})


if __name__=='__main__':
    print(json.dumps(audit(),indent=2,allow_nan=False))
