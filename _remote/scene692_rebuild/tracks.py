"""Train-only instance roster. State in metres, origin at first ego, axes unchanged."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B.parent/'ego692_e2e_20261220'))
from lidar692 import records,pose,sha,SOURCE
TARGET='9tWcSOmR5vZDNsHHEMTrJA'
FIT=[i for i in range(198) if i%5!=4]

def main():
    z=np.load(B/'pose/poses.npz')
    origin=z['T_source_ego0'][:3,3]
    tracks={}
    for r,m in records(B/'data/source.tfrecord',FIT):
        assert r%5!=4
        ego=pose(m.pose)
        for obj in m.laser_labels:
            if obj.type not in (1,2,4):continue
            b=obj.box
            t=ego.copy()
            t[:3,3]=(ego@[b.center_x,b.center_y,b.center_z,1])[:3]-origin
            R=ego[:3,:3]@Rotation.from_euler('z',b.heading).as_matrix()
            t[:3,:3]=Rotation.from_euler('z',np.arctan2(R[1,0],R[0,0])).as_matrix()
            tracks.setdefault(obj.id,dict(kind=obj.type,obs={} ))['obs'][r]=(t,[b.length,b.width,b.height])
    roster=[]
    for k in [TARGET]+sorted(set(tracks)-{TARGET}):
        row=tracks[k]
        observed=row['obs']
        poses=np.stack([v[0][:3,3] for v in observed.values()])
        # The stationary street and parked cars share a rigid frame.
        motion=np.linalg.norm(np.ptp(poses[:,:2],axis=0))
        if row['kind']==1 and motion<.75 and len(poses)>=3:continue
        roster.append(dict(id=k,kind=row['kind'],span_m=round(float(motion),3),train=len(poses)))
    n=len(roster)
    T=np.tile(np.eye(4),(198,n,1,1))
    avail=np.zeros(T.shape[:2],bool)
    size=np.zeros((198,n,3))
    for j,item in enumerate(roster):
        for r,(t,dim) in tracks[item['id']]['obs'].items():
            avail[r,j]=True
            T[r,j]=t
            size[r,j]=dim
    assert not avail[4::5].any()
    for r in range(4,198,5):
        a=avail[r-1]&avail[r+1]
        avail[r]=a
        T[r,a,:3,3]=.5*(T[r-1,a,:3,3]+T[r+1,a,:3,3])
        size[r,a]=.5*(size[r-1,a]+size[r+1,a])
        u=T[r-1,a,:2,0]+T[r+1,a,:2,0]
        T[r,a,:3,:3]=Rotation.from_euler('z',np.arctan2(u[:,1],u[:,0])).as_matrix()
    assert avail[:,0].all()
    check=z['T_source_actor'].copy()
    check[:,:3,3]-=origin
    np.testing.assert_allclose(T[:,0],check,atol=1e-7)
    np.savez(B/'motion.npz',T=T,avail=avail,size=size,origin=origin)
    report=dict(source=SOURCE,train=FIT,heldout='neighbours only',actors=roster,sha=sha(B/'motion.npz'))
    (B/'motion.json').write_text(json.dumps(report,indent=2)+'\n')
    print('train',len(FIT),'roster',n,roster[0])
if __name__=='__main__':main()
