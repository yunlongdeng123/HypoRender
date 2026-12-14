"""Offline overlap repair. Preserve the original ReCam outputs and physical states."""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from tri_audit import CAM, checks, Camera, visual, png, require

cv2.setNumThreads(1)


def smooth(x):
    v=np.clip(x,0.,1.)
    return v*v*(3-2*v)


def gaussian(x,sigma):
    return cv2.GaussianBlur(x,(0,0),sigma)


def taper(view,other):
    # Rotate full-resolution rays between the physical cameras. At finite
    # depths parallax varies across surfaces, so include a soft margin.
    y,x=np.mgrid[:480,:832:4].astype('f')
    t=np.linalg.solve(other["T_map_camera"],view["T_map_camera"])
    p=other["K"] @ t[:3,:3] @ np.linalg.inv(view["K"])
    a,b,c=[r[0]*x+r[1]*y+r[2] for r in p]
    u=a/c
    dist=np.minimum(u,831-u)
    return cv2.resize(smooth((dist+84.)/82.)*(c>0),(832,480))


def stabilize(y,source,mask):
    # Align high-contrast structures to the rendered rays before compensating
    # the local low-frequency exposure drift. Never import another view's RGB.
    g=lambda a:cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(np.uint8)
    a,b=g(source),g(y)
    flow=cv2.calcOpticalFlowFarneback(gaussian(a,1.5),gaussian(b,1.5),None,.5,3,31,4,7,1.5,0)
    v,u=np.indices(mask.shape,dtype='f')
    flow=cv2.GaussianBlur(flow,(0,0),10.,sigmaY=46.)
    flow*=smooth((16.-np.linalg.norm(flow,axis=2))/5.)[...,None]
    sample=cv2.remap(y,u+flow[:,:,0],v+flow[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    err=lambda z:gaussian(np.abs(z-source).mean(2),9.)
    gain=err(y)-err(sample)
    w=smooth(cv2.GaussianBlur(gain,(0,0),5.,sigmaY=32.)/4.)*mask
    r=y+w[...,None]*(sample-y)
    delta=r-source
    lo=gaussian(delta,8)
    # Suppress new low-frequency colour in the overlap. Keep fine detail.
    # Avoid re-introducing chromatic smears from disoccluded areas.
    lo=.65*lo+.35*lo.mean(2,keepdims=True)
    low=lo/np.sqrt(1+(np.max(abs(lo),axis=2,keepdims=True)/4.)**2)
    hi=delta-lo
    detail=hi/np.sqrt(1+(np.max(abs(hi),axis=2,keepdims=True)/48.)**2)
    mix=mask*smooth((gaussian(abs(delta).mean(2),7.)-6.)/13.)
    return r+mix[...,None]*(detail+low-delta)


def correct(views,full):
    result={}
    for cam,v in views.items():
        a=full[cam]
        y=a.astype('f')
        peers=visual.SIDES if cam=="front" else ["front"]
        mask=np.maximum.reduce([taper(v,views[k]) for k in peers])
        source=v["original"].astype('f')
        revised=y.copy()
        for strip in [slice(0,204),slice(-204,None)]:
            if mask[:,strip].max()>.001:
                revised[:,strip]=stabilize(y[:,strip],source[:,strip],mask[:,strip])
        result[cam]=np.rint(revised).clip(0,255).astype(np.uint8)
    return result


def load_frame(cameras,i):
    views={k:v.frame(i) for k,v in cameras.items()}
    frames={}
    for k,v in cameras.items():
        r=v.join["rows"][i]
        frames[k]=png(r["path"],r["sha256"])
        start=0 if i<99 else 78
        src=v.windows[start][0][i-start]["source"]
        views[k]["original"]=png(src["path"],src["sha256"])
    return views,frames


def score(views,frames):
    full={k:dict(v,output=visual.half(frames[k])) for k,v in views.items()}
    result={}
    for j,s in enumerate(visual.SIDES):
        m,errors=visual.pair_score(full["front"],full[s],s,full[visual.SIDES[1-j]])
        result[s]=dict(**m,errors=errors)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("raw",nargs="+",type=int)
    p.add_argument("--review",type=Path)
    args=p.parse_args()
    root=args.root.resolve(strict=True)
    d,s=checks(root)
    cams={c:Camera(root,s,c,d) for c in CAM}
    for i in args.raw:
        v,f=load_frame(cams,i)
        out=correct(v,f)
        m=score(v,out)
        print(i,*(str([r["all"]["output"],r["static"]["excess"],r["dynamic"].get("excess"),r["errors"]]) for r in m.values()),flush=True)
        if args.review:
            args.review.mkdir(exist_ok=True)
            for c in CAM:
                name=args.review/f"{s.case}_{c}_{i:03d}.png"
                require(not name.exists() and cv2.imwrite(str(name),out[c][:,:,::-1]),"Review export")
