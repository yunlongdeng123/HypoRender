"""Offline CPU test of rigid surface appearance fusion in the registered 35K scene.

Run on the S1 host at metric/progressive with CUDA_VISIBLE_DEVICES=, -B and
one BLAS/OMP thread. Run lateral_surface.py then repeat with --publish after
review. All outputs are isolated in lateral_surface01. No same-frame colour
donors. Depth and pose from
the target observation may be used to establish geometry and visibility.
"""
import os
import json
import argparse
from pathlib import Path

import numpy as np
import cv2
from scipy.spatial.transform import Rotation
import torch
from PIL import Image

from tri_observation import Scene, png, NATIVE, digest, read, sha, MODEL, require
from native_adapter import gpu, ROOT
import cpu_backend

require(os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU diagnostics only")
cv2.setNumThreads(1)
torch.set_num_threads(1)
LEFT="front_left"
NAMES=("log","right025","right05","left05")
ACTORS=("a10","a1")
POLE=list(range(54,63))
CAR=list(range(140,151))
POLE_DONORS=[50,51,52,53,55,56,57]
VEHICLE_RANGE=list(range(110,155))
CAR_DONORS=[i for i in VEHICLE_RANGE if i%5!=4 and i<149 and i!=145]
Y,X=np.indices((320,480))
ANCHOR=cpu_backend.ANCHOR


def rnd(x):
    return np.round(np.asarray(x,float),4).tolist()


def mean(x):
    return rnd(np.mean(x)) if len(x) else None


def mae(x,y):
    return rnd(np.mean(abs(x.astype(float)-y))) if len(x) else None


def mat(r,p):
    m=np.eye(4)
    m[:3,:3],m[:3,3]=r,p
    return m


def tx(t,p):
    return p@t[:3,:3].T+t[:3,3]


def proj(k,xyz):
    v=xyz@k.T
    return v[:,:2]/v[:,2:]


def xyz_at(k,uv,z):
    return (np.column_stack((uv,np.ones(len(uv)))) @ np.linalg.inv(k).T)*z[:,None]


def interp(arr,uv,kind=cv2.INTER_LINEAR):
    return cv2.remap(arr,uv.astype("f")[:,None,:],None,kind)[:,0]


def rot(q):
    return Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()


def blend(native,y,x,rgb,w):
    out=native.copy()
    out[y,x]=np.rint(native[y,x]*(1-w[:,None])+rgb*w[:,None]).clip(0,255).astype("uint8")
    return out


def merge(values,weights):
    """Reweight colour disagreements after an initial weighted estimate."""
    a,w=np.array(values),np.asarray(weights,float)
    def rgb():
        return (a*w[:,:,None]).sum(0)/np.maximum(w.sum(0)[:,None],1e-6)
    residual=np.mean(abs(a-rgb()),axis=2)
    w*=1/np.sqrt(1+(residual/24)**2)
    return rgb(),(w>.02).sum(0),w.sum(0)


class Bank:
    """TrackBank.pose in metric units on the CPU. No asset or slot updates."""
    def __init__(self):
        cfg=read(gpu.S/"config_C.json")
        obj=torch.load(str(ANCHOR/"inference.pt"),weights_only=True,map_location="cpu",mmap=True)
        require(obj["step"]==35000 and obj["method"]=="SH" and 35000>cfg["editable_freeze_pose_until"],"35K")
        self.bank={k:v.detach().numpy() for k,v in obj["bank"].items()}
        self.cfg=cfg
        self.train=np.flatnonzero(np.arange(199)%5!=4)
        with np.load(ANCHOR/"aux070_0.npz",allow_pickle=False) as d:
            self.a={k:d[k] for k in ["O","centers","model_scale","actor_rot","origin","actors","available"]}
        a=self.a
        require(list(a["actors"])==cfg["dynamic_actor_ids"],"Training owner slots")
        self.rest={int(t):mat(a["O"].T@a["actor_rot"][j],a["origin"]+a["O"].T@a["centers"][j])
                   for j,t in enumerate(a["actors"]) if a["available"][j]}

    def residual(self,i):
        idx=np.searchsorted(self.train,i)
        a=self.bank["residual"]
        return a[idx] if self.train[idx]==i else (a[idx-1]+a[idx])*.5

    def pose(self,v):
        a=self.a
        t=(v["model_timestamp"]+1.98)/.02
        i=int(t)
        w=t-i
        interp=lambda b:b[i]*(1-w)+b[i+1]*w
        z=np.tanh(self.residual(i)*(1-w)+self.residual(i+1)*w)
        p=interp(self.bank["base_positions"])/a["model_scale"]+z[:,:3]*self.cfg["editable_pose_translation_bound_m"]
        r=np.radians(self.cfg["editable_pose_rotation_bound_deg"])/2
        q=rot(interp(self.bank["base_quaternions"]))@rot(np.column_stack([np.ones(len(z)),z[:,3:]*r]))
        return {int(tg):mat(a["O"].T@q[j],a["origin"]+a["O"].T@p[j])
                for j,tg in enumerate(a["actors"]) if self.bank["available"][round(t),j]}


class Frame:
    def __init__(self,s,i,data):
        self.i=i
        v=self.v=s.photos[i,LEFT]
        self.K,self.T=gpu.calibration(v)
        self.rgb=png(v["image"],v["input_sha256"]["image"],size=NATIVE)
        require(sha(v["instance"])==v["input_sha256"]["instance"], "Labels")
        self.label=np.array(Image.open(v["instance"]))
        self.native,self.owner,self.poses={},{},{}
        for c,(folder,rows) in data.items():
            row=rows[i]
            root=folder/f"raw{i:03d}"
            require(row==read(root/"receipt.json") and row["gold_error"]==0,"Native")
            def load(key):
                return png(root/(key+".png"),row["files"][key+".png"],"owner" in key,NATIVE)
            if c=="right025":
                self.native["log"],self.owner["log"]=load("base"),load("base_owner")
                self.poses["log"]=self.T
            elif i < min(POLE):
                continue
            elif i not in POLE:
                require(row["base"]==row["rgb"]==digest(self.native["log"].tobytes()),"Post-return input")
                continue
            tt=self.T.copy()
            tt[:3,3]+=s.plans[c][i]["ego_delta_map_m"]
            require(row["edit"]["ego_delta"]==s.plans[c][i]["ego_delta_map_m"] and
                    np.allclose(tt[:3,:3],np.array(row["camera"])[:3,:3],atol=1e-8),"Camera")
            self.native[c],self.owner[c],self.poses[c]=load("native"),load("owner"),tt
        self.base=self.native["log"]
        self.tags=self.owner["log"]
        if i in POLE_DONORS or i in CAR_DONORS:
            require(v["train"], "Only training RGB anchors")
        if i<100:
            require(sha(v["depth"])==v["input_sha256"]["depth"],"LiDAR")
            with np.load(v["depth"]) as z:
                self.lidar=z["depth"]

    def dynamic(self,bank,be,tags):
        self.model=bank.pose(self.v)
        motion={k:self.model[k]@np.linalg.inv(bank.rest[k]) for k in tags}
        rgb,z,alpha,owner=be.frame.render(self.T@np.linalg.inv(be.T),motion,(be.tags|{0})-set(tags))
        self.depth,self.alpha,self.actor=z.copy(),alpha.copy(),owner.copy()
        mask=np.isin(self.tags,tags)
        require(not mask.any() or (self.actor[mask]==self.tags[mask]).mean()>.997,"Pose replay")
        trusted=mask&(alpha>.98)
        self.replay=mae(rgb[:,:,::-1][trusted],self.base[trusted])
        require(self.replay is None or self.replay<2,"Independent render mismatch")


def actor_pixels(f,tag):
    y,x=np.nonzero((f.tags==tag)&(f.actor==tag)&(f.alpha>.5))
    surf=xyz_at(f.K,np.column_stack((x,y)),f.depth[y,x])
    p=tx(np.linalg.inv(f.model[tag])@f.T,surf)
    return y,x,p


def donor(f,tag,p):
    pts=tx(np.linalg.inv(f.T)@f.model[tag],p)
    uv=proj(f.K,pts)
    val=lambda v:interp(v,uv,cv2.INTER_NEAREST)
    du=np.abs(val(f.depth)-pts[:,2])
    valid=(val(f.tags)==tag)&(val(f.actor)==tag)&(val(f.label)==tag)&(val(f.alpha)>.66)
    tol=.17+.009*pts[:,2]
    return uv,valid&(du<tol*1.8),du/tol


def vehicle(target,anchors,tag):
    """Project target visible 3D points into other independently posed source observations."""
    y,x,p=actor_pixels(target,tag)
    values,weights=[],[]
    for f in anchors:
        if f.i==target.i or abs(f.i-target.i)>9:
            continue
        uv,allowed,r=donor(f,tag,p)
        values.append(interp(f.rgb,uv,cv2.INTER_CUBIC))
        weights.append(allowed*np.exp(-.5*r*r-abs(f.i-target.i)/3.5))
    if len(values)<2:
        return target.base,0
    rgb,n,w=merge(values,weights)
    conf=(n>=2)*np.clip(w/.65,0,1)*np.clip((target.alpha[y,x]-.5)/.35,0,1)
    result=blend(target.base,y,x,rgb,conf)
    require(np.array_equal(result[target.tags!=tag],target.base[target.tags!=tag]),"Owner spill")
    return result,int((conf>0).sum())


def vehicle_score(f,tag,rgb):
    mask=f.tags==tag
    a=rgb[mask].astype(float)
    r,g,b=a.T
    grad=lambda x,y:cv2.Sobel(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.CV_32F,x,y)/8
    return dict(mae=mae(a,f.rgb[mask]),rgb=rnd(a.mean(0)),gradient=mean(np.hypot(grad(1,0),grad(0,1))[mask]),
                red_floor_pct=rnd((r<=3).mean()*100),cyan_pct=rnd(((g-r>40)&(b-r>40)).mean()*100))


def temporal(f,g,tag):
    y,x,p=actor_pixels(f,tag)
    uv,ok,_=donor(g,tag,p)
    if not np.any(ok):
        return None
    out={}
    for k,a,b in (("actual",f.rgb,g.rgb),("native",f.base,g.base),("candidate",f.fixed,g.fixed)):
        out[k]=mae(a[y[ok],x[ok]],interp(b,uv[ok]))
    return dict(pixel_pairs=int(ok.sum()),**out)

def load_frames(s,indices):
    data={}
    for name in NAMES[1:]:
        d=Path.cwd()/"gpu_runs"/(name+"_full01")
        done=read(d/"complete.json")
        require(done["verified"] and done["checkpoint"]==MODEL and done["case"]==name,"Binding")
        folder=d/"native"/name/LEFT
        data[name]=folder,read(folder/"complete.json",done["receipts"][LEFT])["rows"]
    return {i:Frame(s,i,data) for i in sorted(indices)}

def shaft_xy(f,t,axis):
    """World axis is [x0, y0, z0] + dz * [sx, sy, 1]."""
    p=tx(np.linalg.inv(t),axis[0])
    r=t[:3,:3].T@axis[1]
    q=(np.arange(320)-f.K[1,2])/f.K[1,1]
    h=(p[1]-p[2]*q)/(r[2]*q-r[1])
    z=p[2]+r[2]*h
    x=f.K[0,0]*(p[0]+h*r[0])/z+f.K[0,2]
    return x,z,h


def shaft_lidar(frames):
    # Cluster the isolated nearest static vertical structure above the road.
    pts=[]
    for i in POLE_DONORS:
        f=frames[i]
        z=f.lidar
        y,x=np.nonzero((Y>=130)&(Y<210)&(z>4)&(z<10)&(f.tags==0))
        if len(y)>60:
            pts.append(tx(f.T,xyz_at(f.K,np.column_stack([x,y]),z[y,x])))
    xyz=np.concatenate(pts)
    seed=np.median(xyz,0)
    core=xyz[np.linalg.norm(xyz[:,:2]-seed[:2],axis=1)<.22]
    require(len(core)>500,"Uncertain pole support")
    return np.median(core,0),len(core)


def shaft_fit(frames,skip):
    center,n=shaft_lidar(frames)
    axis=np.array([center,[0.,0.,1.]])
    # Fit the 3D centre and tilt using only other calibrated camera observations.
    for j in range(3):
        lhs,rhs,widths=[],[],[]
        for i in POLE_DONORS:
            if i==skip:
                continue
            f=frames[i]
            line,z,h=shaft_xy(f,f.T,axis)
            xx=np.rint(line).astype(int)[:,None]+np.arange(-16,17)
            red=f.rgb[np.arange(320)[:,None],xx.clip(0,479),0]
            w=np.clip((red.astype(float)-130)/30,0,1)
            weights=w*(np.abs(xx-line[:,None])<(17 if j==0 else 9))
            width=weights.sum(1)
            u=(xx*weights).sum(1)/width.clip(1e-5)
            ok=(line>18)&(line<462)&(width>3)&(width<18)&(np.abs(u-line)<(14 if j==0 else 3.5))
            ok&=((np.arange(320)<115)|(np.arange(320)>215))
            px=(u[ok]-f.K[0,2])/f.K[0,0]
            a=f.T[:3,0]-px[:,None]*f.T[:3,2]
            lhs.append(np.column_stack([a[:,:2],a[:,:2]*h[ok,None]]))
            rhs.append(a@f.T[:3,3]-a[:,2]*(center[2]+h[ok]))
            widths.append(width[ok]*z[ok]/f.K[0,0])
        A,b=np.concatenate(lhs),np.concatenate(rhs)
        require(len(A)>300,"Insufficient shaft observations")
        # Bound depth drift using the measured lidar cross-section.
        prior=np.diag([.4,.4,1.,1.])
        params=np.r_[center[:2],0.,0.]
        for _ in range(8):
            wt=(1+((A@params-b)/.012)**2)**(-.25)
            params=np.linalg.lstsq(np.vstack([A*wt[:,None],prior]),np.r_[b*wt,prior@np.r_[center[:2],0.,0.]],rcond=None)[0]
        axis[:,:2]=params.reshape(2,2)
    diameter=float(np.median(np.concatenate(widths)))
    return axis,diameter,dict(axis=rnd(axis),diameter_m=rnd(diameter),lidar_xy=rnd(center[:2]),
            lidar_n=n,pixel_rays=len(b),residual_m=rnd(np.median(abs(A@params-b))))

def shaft_support(be,frames,axis):
    """Isolate existing 35K centres in a metric tube for independent visibility tests."""
    cache={}
    raw=be.frame.raw
    old=raw[:,3].copy()
    origin=be.frame.origin[:3,3]
    rel=raw[:,:3]-(axis[0]-origin).astype('f')
    close=np.linalg.norm(rel[:,:2]-rel[:,2:]*axis[1,:2],axis=1)<.38
    tasks=[]
    for i,f in frames.items():
        if i>=100:
            continue
        for name,t in f.poses.items():
            if name!="log" and i not in POLE:
                continue
            x,_,_=shaft_xy(f,t,axis)
            if x.max()>=-22 and x.min()<502:
                tasks.append((i,name,t))
    try:
        for i,name,t in tasks:
            d=t@np.linalg.inv(be.T)
            _,z,a,_=be.frame.render(d,{},be.tags)
            cache[i,name]={"full":z.copy()}
        raw[~close,3]=0
        for i,name,t in tasks:
            d=t@np.linalg.inv(be.T)
            _,z,a,_=be.frame.render(d,{},be.tags)
            cache[i,name].update(z=z.copy(),alpha=a.copy())
    finally:
        raw[:,3]=old
    return cache


def shaft_geometry(f,t,axis,diameter):
    """Nearest ray intersection with the fitted finite-radius vertical cylinder."""
    center,z,h=shaft_xy(f,t,axis)
    width=diameter*f.K[0,0]/z*np.sqrt(1+((center-f.K[0,2])/f.K[0,0])**2)
    y,x=np.nonzero(abs(X-center[:,None]) < .5*width[:,None])
    rays=xyz_at(f.K,np.column_stack([x,y]),np.ones(len(x)))@t[:3,:3].T
    direction=axis[1]/np.linalg.norm(axis[1])
    diff=t[:3,3]-axis[0]
    b=diff-np.dot(diff,direction)*direction
    r=rays-(rays@direction)[:,None]*direction
    rr=(r*r).sum(1)
    rb=r@b
    disc=rb**2-rr*(b@b-(.5*diameter)**2)
    depth=(-rb-np.sqrt(np.maximum(disc,0)))/rr
    xyz=t[:3,3]+rays*depth[:,None]
    normal=(b+r*depth[:,None])/(.5*diameter)
    return y,x,xyz,depth,normal,disc>0


def shaft(f,name,frames,cache,axis,diameter):
    t=f.poses[name]
    native=f.native[name]
    if (f.i,name) not in cache:
        return native,0
    y,x,p,z,norm,valid=shaft_geometry(f,t,axis,diameter)
    if not len(x):
        return native,0
    valid&=f.owner[name][y,x]==0
    geo=cache[f.i,name]
    dz=abs(geo["z"][y,x]-z)
    alpha=geo["alpha"][y,x]
    valid&=(dz<.60)&(geo["full"][y,x]>z-.25)&(alpha>.08)
    samples,weights=[],[]
    for k in POLE_DONORS:
        if k==f.i:
            continue
        g=frames[k]
        src=cache[k,"log"]
        q=tx(np.linalg.inv(g.T),p)
        uv=proj(g.K,q)
        rays=g.T[:3,3]-p
        face=np.sum(norm*rays,1)/np.linalg.norm(rays,axis=1)
        donor=(face>.12)&(uv[:,1]>1)&(uv[:,1]<318)&(uv[:,0]>1)&(uv[:,0]<478)
        near=interp(src["alpha"],uv)
        donor&=(interp(g.tags,uv,cv2.INTER_NEAREST)==0)&(near>.08)
        donor&=(abs(interp(src["z"],uv)-q[:,2])<.60)&(interp(src["full"],uv)>q[:,2]-.25)
        samples.append(interp(g.rgb,uv))
        weights.append(donor*np.clip(face*2,0,1)*np.exp(-abs(k-f.i)/5))
    value,count,w=merge(samples,weights)
    opacity=valid*(count>=2)*np.clip(w/.8,0,1)*np.clip(alpha/.25,0,1)
    center,zd,_=shaft_xy(f,t,axis)
    thick=diameter*f.K[0,0]/zd
    region=np.abs(X-center[:,None])<thick[:,None]*.6
    red=np.clip((native[:,:,0].astype(float)-130)/30,0,1)
    fraction=(red*region).sum(1)/thick
    fraction=cv2.GaussianBlur(fraction[:,None],(1,25),5).ravel()
    deficit=np.clip((.91-fraction)/.30,0,1)
    opacity*=deficit[y]**2*(3.-2*deficit[y])
    out=blend(native,y,x,value,opacity)
    require(np.array_equal(out[f.owner[name]!=0],native[f.owner[name]!=0]),"Foreground spill")
    return out,int((opacity>0).sum())


def shaft_score(f,name,rgb,axis,diameter):
    x,z,h=shaft_xy(f,f.poses[name],axis)
    yy=(Y[:,0]>=140)&(Y[:,0]<180)
    if not ((x[yy]>=20)&(x[yy]<460)).all():
        return None
    j=np.rint(x).astype(int)[:,None]+np.arange(-14,15)
    r=rgb[np.arange(320)[:,None],j.clip(0,479),0].astype(float)
    w=np.clip((r-130)/30,0,1)
    width=w.sum(1)
    mid=np.sum(w*j,axis=1)/width.clip(1e-6)
    ref=shaft_xy(f,f.T,axis)[0]
    mask=(abs(X-x[:,None])<.5*f.K[0,0]*diameter/z[:,None]+2)
    return dict(visible_center=rnd(np.median(mid[yy])),equivalent_width=rnd(np.median(width[yy])),
                projected_center=rnd(np.median(x[yy])), expected_shift=rnd(np.median((x-ref)[yy])),
                edge_rms=rnd(np.sqrt(np.mean((mid[yy]-x[yy])**2))),
                native_view_mae=mae(rgb[mask],f.rgb[mask]) if name=="log" else None)

def smooth(x):
    t=float(np.clip(x,0,1))
    return t*t*(3-2*t)


def fade(original,prediction,level):
    return np.rint(original*(1-level)+prediction*level).clip(0,255).astype('uint8')


def compare(frame,candidate):
    return int(np.any(frame!=candidate,axis=2).sum())


def grouped(rows,fields):
    return {k:mean([r[k] for r in rows if r[k] is not None]) for k in fields}


def car_stats(rows):
    def stats(ids):
        subset=[a for a in rows if a["raw"] in ids]
        out={k:grouped([a[k] for a in subset],["mae","gradient","red_floor_pct","cyan_pct"])
             for k in ("actual","native","candidate")}
        out["temporal_mae"]=grouped([a["temporal"] for a in subset if a.get("temporal")],
                                     ["actual","native","candidate"])
        out.update(count=len(subset),better=sum(r["candidate"]["mae"]<r["native"]["mae"] for r in subset),
                   changed=sum(r["changed"] for r in subset))
        return out
    return dict(focus=stats(CAR),all=stats(range(199)))


def vehicle_test(frames,be,sc,collect):
    # Probe coverage was expanded in both directions on the same frozen data.
    # a1 lost support on distant extrapolation after 150. Fade before this gap.
    weights={"a10":(109,111,150,154),"a1":(135,138,146,151)}
    bank=Bank()
    sanity=bank.pose(sc.photos[70,LEFT])
    require(max(abs(v-sanity[t]).max() for t,v in bank.rest.items())<1e-5, "TrackBank mismatch")
    tags=[sc.owner_ids[k] for k in ACTORS]
    for i in VEHICLE_RANGE:
        frames[i].dynamic(bank,be,tags)
    records={a:[] for a in ACTORS}
    for i in VEHICLE_RANGE:
        f=frames[i]
        f.fixed=f.base.copy()
        strength={}
        for a,k in zip(ACTORS,tags):
            t0,t1,t2,t3=weights[a]
            if not t0<i<t3:
                continue
            level=smooth((i-t0)/(t1-t0))*smooth((t3-i)/(t3-t2))
            mask=f.tags==k
            if not mask.any():
                continue
            anchors=[frames[r] for r in CAR_DONORS if abs(i-r)<=9 and i!=r]
            cand,n=vehicle(f,anchors,k)
            f.fixed[mask]=fade(f.base[mask],cand[mask],level)
            stat={name:vehicle_score(f,k,rgb) for name,rgb in
                  (("actual",f.rgb),("native",f.base),("candidate",f.fixed))}
            timing=temporal(f,frames[i-1],k) if i-1>t0 else None
            strength[a]=rnd(level)
            records[a].append(dict(raw=i,donors=[v.i for v in anchors],owner_n=int(mask.sum()),
                 supported=n,changed=compare(f.base[mask][None],f.fixed[mask][None]),strength=rnd(level),
                 cpu_replay_mae=f.replay,temporal=timing,**stat))
        changed=np.any(f.base!=f.fixed,axis=2)
        require(not np.any(changed & ~np.isin(f.tags,tags)),"Non-target change")
        if changed.any():
            collect[i]=(f.fixed,"vehicles",max(strength.values()),strength)
    return dict(anchors=CAR_DONORS,fade=weights,holdout_focus=145,
                actors={a:dict(rows=r,**car_stats(r)) for a,r in records.items()})


def pole_test(frames,be,collect):
    # Leave the inspected 058 RGB out of the geometry and all colour lookups.
    axis,diam,fit=shaft_fit(frames,None)
    require(.09<diam<.23 and fit["residual_m"]<.02 and
            np.linalg.norm(axis[0,:2]-fit["lidar_xy"])<.32,"Ill-conditioned pole")
    cache=shaft_support(be,frames,axis)
    series={n:[] for n in NAMES}
    for i in POLE:
        f=frames[i]
        ax,dia,fit_loo=shaft_fit(frames,i)
        level=smooth((i-53)/3)
        f.repairs={}
        for name in NAMES:
            out,n=shaft(f,name,frames,cache,ax,dia)
            original=f.native[name]
            corrected=fade(original,out,level)
            f.repairs[name]=corrected
            count=compare(original,corrected)
            if name=="right025" and count:
                collect[i]=(corrected,"pole",rnd(level),{"pole":rnd(level)})
            scores={k:shaft_score(f,name,rgb,ax,dia) for k,rgb in (("candidate",corrected),("native",original))}
            if name=="log":
                scores["actual"]=shaft_score(f,name,f.rgb,ax,dia)
            series[name].append(dict(raw=i,changed=count,strength=rnd(level),supported=n,
                                      cylinder=fit_loo,**scores))
    stats={}
    for name,rows in series.items():
        stats[name]={}
        for kind in ("native","candidate"):
            active=[r for r in rows if r[kind] is not None and series["log"][r["raw"]-54][kind] is not None]
            widths=[r[kind]["equivalent_width"] for r in active]
            offset=[r[kind]["visible_center"]-r[kind]["projected_center"] for r in active]
            shifts=[r[kind]["visible_center"]-series["log"][r["raw"]-54][kind]["visible_center"]
                    -r[kind]["expected_shift"] for r in active]
            stats[name][kind]=dict(count=len(active),median_width=rnd(np.median(widths)),
                 width_step_mae=mean(abs(np.diff(widths))),centre_step_mae=mean(abs(np.diff(offset))),
                 parallax_mae=mean(abs(np.asarray(shifts))),
                 native_view_mae=mean([r[kind]["native_view_mae"] for r in active]) if name=="log" else None)
    return dict(anchors=POLE_DONORS,holdout_focus=58,fit=fit,rows=series,stats=stats)


def put(path,body):
    if not path.exists():
        temp=path.with_suffix(".tmp")
        with temp.open("xb") as f:
            f.write(body)
        temp.rename(path)
    require(path.read_bytes()==body,"Existing output differs "+str(path))
    return sha(path)


def store(path,value):
    return put(path,(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode())


def preview(d,frames):
    # Contact sheets only, never model inputs.
    images={}
    for group,ids in (("cars",[141,145,149]),("pole",[56,57,58,59])):
        panels=[]
        for i in ids:
            f=frames[i]
            if group=="cars":
                panels.append(np.hstack([x[136:273] for x in (f.rgb,f.base,f.fixed)]))
            else:
                row=[]
                for name in ("log","right025","right05","left05"):
                    center=shaft_xy(f,f.poses[name],shaft_fit(frames,i)[0])[0]
                    left=max(0,int(center[160]-33))
                    for x in ([f.rgb] if name=="log" else [])+[f.native[name],f.repairs[name]]:
                        row.append(x[:,left:left+66])
                panels.append(np.hstack(row))
        image=np.vstack(panels)
        path=d/(group+".png")
        images[path.name]=put(path,cv2.imencode(".png",image[:,:,::-1])[1].tobytes())
    return images


def publish(d,sc,collect,report):
    case="right025"
    dest=d/case/LEFT
    dest.mkdir(exist_ok=True,parents=True)
    root=Path.cwd()/"gpu_runs/right025_full01"
    src=root/"native"/case/LEFT
    h=sha(src/"complete.json")
    require(h==read(root/"complete.json")["receipts"][LEFT],"Source changed")
    original=read(src/"complete.json",h)["rows"]
    series=[]
    for i,r in enumerate(original):
        sc.calibration(i,LEFT,r)
        native=src/f"raw{i:03d}/native.png"
        native_sha=r["files"]["native.png"]
        im=png(native,native_sha,size=NATIVE)
        require(digest(im.tobytes())==r["rgb"],"Original data")
        out,route,strength,by_actor=collect.get(i,(im,"native",0.,{}))
        dst=dest/f"raw{i:03d}.png"
        changed=compare(out,im)
        if route=="native":
            body=native.read_bytes()
        else:
            require(changed>0 and (route=="pole" and i in POLE or route=="vehicles" and i in VEHICLE_RANGE),
                    "Unexpected edit")
            body=cv2.imencode(".png",out[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2])[1].tobytes()
        digest_png=put(dst,body)
        actual=png(dst,digest_png,size=NATIVE)
        require(np.array_equal(out,actual) and ((digest_png==native_sha)==(route=="native")),
                "Unverified output image")
        series.append(dict(raw=i,timestamp_us=sc.timestamps[i],path=str(dst),sha256=digest_png,
            rgb_sha256=digest(out.tobytes()),native_sha256=native_sha,native_rgb_sha256=r["rgb"],
            changed=changed,route=route,strength=strength,strength_by_actor=by_actor))
    require([r["raw"] for r in series]==list(range(199)),"Incomplete source sequence")
    counts={route:sum(x["route"]==route for x in series) for route in ("native","vehicles","pole")}
    out=dict(verified=True,case=case,camera=LEFT,method="lateral_surface",checkpoint=MODEL,frames=199,
        fps=10,rows=series,native_sha256=h,script_sha256=report["script_sha256"],counts=counts,
        review=str(d/"review.json"),review_sha256=sha(d/"review.json"),gpu_queries=0,training=0,
        changed_pixels=sum(x["changed"] for x in series),recam=False,offline_only=True)
    out_path=dest/"complete.json"
    return dict(sha256=store(out_path,out),path=str(out_path),counts=counts,changed_pixels=out["changed_pixels"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--publish",action="store_true")
    a=p.parse_args()
    d=Path.cwd()/"lateral_surface01"
    require(not d.is_symlink() and d.resolve()==d,"Unexpected destination")
    d.mkdir(exist_ok=True)
    src_hash=sha(Path(__file__))
    sc=Scene("right025")
    ids=set(POLE+POLE_DONORS+VEHICLE_RANGE)
    frames=load_frames(sc,ids)
    audit=read(ANCHOR/"audit.json")
    for n in ("aux070_0.npz","raw070_0.npz"):
        require(gpu._sha(ANCHOR/n)==audit["files"][n],"Wrong geometry cache")
    be=cpu_backend.Backend(0)
    require(be.frame.threads==1 and not torch.cuda.is_initialized(),"Resource constraint")
    collect={}
    car=vehicle_test(frames,be,sc,collect)
    pole=pole_test(frames,be,collect)
    require(not torch.cuda.is_initialized() and sha(Path(__file__))==src_hash,"Runtime changed")
    images=preview(d,frames)
    report=dict(verified=True,scope="right025/front_left geometry-constrained input test, offline only",
        camera=LEFT,checkpoint=MODEL,script_sha256=src_hash,actor_catalog_sha256=sc.scene["catalog_sha256"],
        source_train_rgb={i:frames[i].v["sha256"] for i in CAR_DONORS+POLE_DONORS},
        backend_sha256=sha(ROOT/"libsplat_metric.so"),payload_sha256=audit["files"]["raw070_0.npz"],
        note="Separate fixed-exposure poses. No frame donates its own colour. Targets 058,145 also excluded "
             "from training-colour lookup in all other frames. Held out for this fusion, not for original 35K. "
             "Pole width is a red-response proxy in native y=140..179, excluding partial or absent shafts. "
             "Temporal car MAE uses reprojection along the target actor between neighbouring observations. "
             "Structural targets in shifted views are not measured ground truth.",
        panels=dict(cars="141,145,149 rows: measured RGB, native, fused",
                    pole="056..059 rows: measured RGB, native and fused for log, right025, right05, left05"),
        cars=car,pole=pole,preview_sha256=images,training=0,gpu_queries=0)
    summary=dict(review_sha256=store(d/"review.json",report),images=images,
                 vehicles={k:v["focus"] for k,v in car["actors"].items()},pole=pole["stats"])
    if a.publish:
        summary["release"]=publish(d,sc,collect,report)
    print(json.dumps(summary,allow_nan=False))


if __name__=="__main__":
    main()
