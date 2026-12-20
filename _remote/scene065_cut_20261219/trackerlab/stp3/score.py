"""Post-hoc world footprint scoring. No network imported."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import numpy as np

D=Path(__file__).resolve().parent
J=D.parents[1]
sys.path.insert(0,str(J))
from world import Scene,rot,read,h
import json

def a17(sc,row,state):
    i=row['raw']
    a=state['actors']['a17']
    T=np.array(row['T_map_ego'])
    assert np.allclose(T,sc.rear(i,state['actors']['ego']),rtol=0,atol=1e-7)
    yaw=math.atan2(T[1,0],T[0,0])
    g=np.arange(200)*.5-49.75
    # Model row is forward, column is left. Evaluate cell centers in world coordinates.
    grid=np.stack(np.meshgrid(g,g,indexing='ij'),axis=-1)
    world_xy=grid@rot(yaw).T+T[:2,3]
    local=(world_xy-a[:2])@rot(a[2])
    half=np.array(sc.dims[i]['a17'][:2])*.5
    roi=(abs(local)<=half).all(axis=-1)
    near=(abs(local)<=half+1).all(axis=-1)&~roi
    location=(np.array(a[:2])-T[:2,3])@rot(yaw)
    assert roi.any() and near.any() and np.linalg.norm(grid[roi].mean(0)-location)<.55
    return roi,near,location

def score(p):
    replay=read(D.parent/'inputs.json')
    rollout=J/replay['case']/'rollout.json'
    assert h(rollout.read_bytes())==replay['rollout']
    sc=Scene()
    trial=read(p)
    assert trial['ok'] and trial['inputs']==h((D.parent/'inputs.json').read_bytes())
    states={s['raw']:s for s in read(rollout)['states'] if 'plan' in s}
    rows=[]
    for rec in trial['steps']:
        r=rec['raw']
        roi,near,loc=a17(sc,replay['frames'][r//5],states[r])
        arr=D/rec['path']
        assert h(arr.read_bytes())==rec['sha256']
        with np.load(arr,allow_pickle=False) as z:
            car=z['vehicle']
            occ=car|z['pedestrian']
            v=z['scores'][0]
            assert np.isfinite(v).all() and car.sum()==rec['vehicle'] and occ.sum()==rec['occupied']
            rows.append(dict(raw=r,center_forward_left_m=loc.round(3).tolist(),
                total=int(roi.sum()),vehicle_hit=int(car[roi].sum()),hit=int(occ[roi].sum()),
                coverage=round(float(occ[roi].mean()),5),vehicle_coverage=round(float(car[roi].mean()),5),
                peak_vehicle_p=round(float(v[roi].max()),6),mean_vehicle_p=round(float(v[roi].mean()),6),
                near_1m_vehicle_rate=round(float(car[near].mean()),5)))
    out=dict(source=p.name,sha256=h(p.read_bytes()),metric='Occupied cell centers / a17 footprint; argmax over 2 classes per head; hit = vehicle OR pedestrian. near_1m is a rectangular border, not labeled background.',
             binding='Same diff115/L1 poses for every arm. GT read after inference.',
             steps=rows)
    dest=p.with_name(p.stem+'_score.json')
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(dest.name,[(r['raw'],r['hit'],r['total'],r['peak_vehicle_p']) for r in rows])

if __name__=='__main__':
    for name in sys.argv[1:]:
        score(D/name)
