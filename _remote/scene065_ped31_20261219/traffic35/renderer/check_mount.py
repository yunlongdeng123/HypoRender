"""Counterfactual identity test for the original world trajectory, in source coordinates."""
import sys, json
from pathlib import Path
from copy import deepcopy
import numpy as np
from geometry import CAMS, Geometry, rigid, sha
root=Path(__file__).resolve().parents[1]
job=root.parent/'scene065_articulated31_r2'
g=Geometry(job,root/'physics/pair.json',2)
for branch in g.frames:
    for frame in g.frames[branch]:
        frame['ego']=deepcopy(frame['original']['ego'])
report={}
for cam, sensor in CAMS.items():
    xyz=[]; rotation=[]; mount=[]; before=[]
    for step in range(81):
        v=g.views[step+70,sensor]
        source=rigid(v['T_source_world_from_camera'])
        E=np.linalg.inv(rigid(v['T_world_from_ego_exposure']))
        m=E@source
        mount.append(m[:3,3])
        before.append((E@rigid(v['T_world_from_camera']))[2,3])
        _,actual,_,_=g.exposure('plain',step,cam)
        xyz.append(float(np.linalg.norm(source[:3,3]-actual[:3,3])))
        rotation.append(float(np.max(abs(source[:3,:3]-actual[:3,:3]))))
    assert max(xyz)<1e-7 and max(rotation)<1e-8
    report[cam]=dict(count=len(xyz),max_m=max(xyz),max_rotation_entry=max(rotation),height_before_m=[min(before),max(before)],
                     mount_translation=np.mean(mount,0).tolist(),drift_m=float(np.ptp(mount,axis=0).max()))
x=dict(reference='original ego in place of simulated ego, each measured exposure',cameras=report,identity_queries=243,
    mounts_checked=len(g.views),source_sha=sha(Path(__file__).with_name('geometry.py')),binding=g.bindings)
(root/'checks/identity_mount.json').write_text(json.dumps(x,indent=2,allow_nan=False))
print(report)
