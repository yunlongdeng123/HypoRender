"""Legacy raster integer pixels. Map each sensor sample back into the legacy image."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
width,height=480,320
v,u=np.indices((height,width),dtype='d')
sensor=np.stack((u,v),axis=2)
def build(K,depth,R,t):
    assert depth.shape==u.shape and (depth>0).sum()>500
    # Nearest old depth within 12 px, taper translation to zero by 18 px.
    mask=depth>0
    d,j=cv2.distanceTransformWithLabels((~mask).astype('B'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    inv=np.zeros(j.max()+1)
    inv[j[mask]]=1./depth[mask]
    inv=inv[j]*np.clip((18-d)/6,0,1)
    rays=np.concatenate((sensor+.5,np.ones((height,width,1))),axis=-1)@np.linalg.inv(K).T
    back=np.einsum('wij,hwj->hwi',R,rays)+inv[:,:,None]*t[None]
    q=back@K.T
    assert (q[:,:,2]>.4).all()
    xy=q[:,:,:2]/q[:,:,2:]-.5
    xy=np.where(abs(xy-sensor)<1e-9,sensor,xy)
    good=((xy>=0)&(xy<=[width-1,height-1])).all(2)
    xy[~good]=sensor[~good]
    return xy,good

def column_transforms(name,cal,V,sign=1.):
    if name=='readout':
        assert cal['direction']==4
        dt=sign*cal['duration']*(.5-(u[0]+.5)/width)
        return Rotation.from_rotvec(dt[:,None]*cal['omega']).as_matrix(),dt[:,None]*cal['vel']
    if name=='pose':
        delta=V@cal['c2w']
        return np.broadcast_to(delta[:3,:3],(width,3,3)),np.broadcast_to(delta[:3,3],(width,3))
    raise ValueError(name)

