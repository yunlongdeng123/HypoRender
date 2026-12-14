"""Short, smooth spatial corrections for apparent motion lag, with no time remapping."""
import numpy as np


def profile(raw):
    if raw.get("sync_pass") is not False or not raw.get("sync_failures"):
        return {}
    centers={c:[] for c in raw["cameras"]}
    for f in raw["sync_failures"]:
        if (f.get("camera") not in centers or f.get("issue")!="motion_matches_shifted_input"
            or f.get("lag") not in (-2,-1,1,2) or not 0<=f["raw"]<199):
            return {}
        centers[f["camera"]].append(f["raw"])
    return {"method":"same_timestamp_optical_flow","max_pixels":15,"fade_frames":10,"centers":centers}


def warp(x,a):
 import cv2
 from tri_align import gaussian, smooth
 def grey(y):return cv2.cvtColor(y.astype(np.uint8),cv2.COLOR_RGB2GRAY)
 g=lambda y:gaussian(grey(y),1.4)
 flow=cv2.calcOpticalFlowFarneback(g(a),g(x),None,.5,3,37,4,7,1.5,0)
 flow=gaussian(flow,6)
 flow*=smooth((15.-np.linalg.norm(flow,axis=2))/4.)[...,None]
 v,u=np.indices(x.shape[:2],dtype='f')
 sample=cv2.remap(x,u+flow[:,:,0],v+flow[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
 err=lambda y:gaussian(np.abs(y-a).mean(2),9.)
 gain=err(x)-err(sample)
 weight=smooth((gaussian(gain,4.)-.15)/3.)
 return x+weight[...,None]*(sample-x)


def apply(plan,cam,i,x,source):
    from tri_align import smooth
    centers=plan["centers"][cam]
    dist=min((abs(i-j) for j in centers),default=199)
    alpha=float(smooth((10.-dist)/8.))
    if alpha==0:
        return x
    return (x+alpha*(warp(x,source)-x)).astype("f")
