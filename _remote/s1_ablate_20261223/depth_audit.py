"""Reproject front LiDAR in the old training coordinates. Validate against the historical cache."""
from isolate import *
import numpy as np
root,r=setup('prior')
sys.path.insert(0,str(r/'engine/scene'))
from waymo_calibration import read_named_camera_calibration,selected_camera_indices
from types import SimpleNamespace
cfg=read(r/'config_C.json')
src=r/'inputs'
scale=np.linalg.norm(np.loadtxt(src/'transform_matrix.txt')[:3,0])
ids=selected_camera_indices(SimpleNamespace(**cfg))
assert ids==[0] and cfg['is_training'] and cfg['paper_lambda_depth']==.1
def inspect(i):
    item=f'0065{i:03}'
    ks,tr=read_named_camera_calibration(src/f'calib/{item}.txt',ids)
    xyz=np.fromfile(src/f'velodyne/{item}.bin',dtype=np.float32).reshape(-1,6)[:,:3]
    p=(np.pad(xyz,((0,0),(0,1)),constant_values=1)@tr[0].T)[:,:3]
    K=ks[0].copy()
    K[:2]*=.25
    uvz=(p*scale)@K.T
    uvz=uvz[uvz[:,2]>0]
    uvz[:,:2]/=uvz[:,2:]
    uvz=uvz[((uvz[:,:2]>=0)&(uvz[:,:2]<[480,320])).all(1)]
    x,y=uvz[:,:2].astype(int).T
    old=np.zeros((320,480))
    old[y,x]=uvz[:,2]
    near=np.full_like(old,np.inf)
    np.minimum.at(near,(y,x),uvz[:,2])
    near[~np.isfinite(near)]=0
    old,near=old.astype('f'),near.astype('f')
    with np.load(r/f'cache/camera_{i:03}.npz') as f:
        assert np.array_equal(K.astype('f'),f['k'])
        assert np.array_equal(old,f['depth'][0]),(i,np.sum(old!=f['depth'][0]),np.max(abs(old-f['depth'][0])))
        car=np.isin(f['labels'],cfg['dynamic_actor_ids'])
    assert np.all(near<=old) and np.array_equal(near>0,old>0)
    diff=(old-near)/scale
    collision=np.bincount(y*480+x,minlength=320*480).reshape(old.shape)>1
    return np.array([[sel.sum(),(collision&sel).sum(),(sel&(diff>0)).sum(),(sel&(diff>.1)).sum(),(sel&(diff>1)).sum()] for sel in (old>0,car&(old>0),~car&(old>0))])
def main():
    training=[i for i in range(199) if i%5!=4]
    rows=np.stack([inspect(i) for i in training])
    v=dict(fields=['valid','collision','changed','more_than_10cm','more_than_1m'],training_views=len(rows),
        scale=scale,old_depth_identical=len(rows),affected_views=(rows[:,:,2]>0).sum(0).tolist(),
        subsets=['all','dynamic_actor_labels','other'],counts=rows.sum(0).tolist(),source=sha(Path(__file__)))
    save(root/'depth_audit.json',v)
    print(v)
if __name__=='__main__':main()
