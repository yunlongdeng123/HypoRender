"""Does a bounded colour transfer across overlapping physical cameras help?

CPU-only held-out diagnostic. Train only on common static surfaces at original
exposure poses. Alternate 24-row blocks with a guard band and reserve every
dynamic point for testing. Never modify a source or a ReCam pair.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"lateral_warp_tri01")]
import lateral_warp_tri as tri
from lateral_warp_tri import lr, wx, pole, surf, require, sha, stats, png, NATIVE, processed


def fit(a,b):
    """Predict RGB at A using RGB at B. Huber regression with an identity prior."""
    weights = np.ones_like(a)
    gain,bias = np.ones(3),np.zeros(3)
    for _ in range(7):
        avg = lambda x:(weights*x).sum(0)/np.maximum(weights.sum(0),1.)
        da,db = a-avg(a),b-avg(b)
        gain = np.clip((avg(da*db)+144)/(avg(db*db)+144),.75,1.25)
        bias = np.clip(avg(a-b*gain),-24.,24.)
        weights = np.minimum(1.,12./np.maximum(abs(a-(b*gain+bias)),1.e-5))
    return gain,bias


def compare(source,reference):
    # For each ray at camera A, retrieve the same visible surface in camera B.
    a,b = source,reference
    s,t = a.geom,b.geom
    xx = wx.X < 125 if tri.CAM.index(b.cam)<tri.CAM.index(a.cam) else wx.X >=355
    y,x = np.nonzero(s.valid&xx&(wx.Y>=24)&(wx.Y<=295))
    tag = s.owner[y,x]
    p = surf.xyz_at(s.K,np.c_[x,y],s.z[y,x])
    q = np.zeros_like(p)
    for k in np.unique(tag):
        if k>0 and (k not in a.positions or k not in b.positions):
            continue
        move = np.eye(4) if k<=0 else b.positions[k]@np.linalg.inv(a.positions[k])
        m = np.linalg.inv(t.T)@move@s.T
        q[tag==k] = surf.tx(m,p[tag==k])
    uv = surf.proj(t.K,q+np.array([0,0,1e-9]))
    keep = (q[:,2]>.5)&(uv[:,0]>=1)&(uv[:,0]<478)&(uv[:,1]>=24)&(uv[:,1]<=295)
    x,y,tag,q,uv = (v[keep] for v in (x,y,tag,q,uv))
    shared = np.ones(len(x),bool)
    for ox,oy in ((0,0),(1,0),(0,1),(1,1)):
        u,v = (np.floor(uv).astype(int)+[ox,oy]).T
        shared &= t.valid[v,u]&(t.owner[v,u]==tag)&(abs(t.z[v,u]-q[:,2])<.2+.032*q[:,2])
    x,y,tag,uv = (v[shared] for v in (x,y,tag,uv))
    require(len(x)>0,"No common projected rays")
    rgb0 = tri.subpixel(a.photo,tri.canvas(np.c_[x,y])).astype(float)
    rgb1 = tri.subpixel(b.photo,tri.canvas(uv)).astype(float)
    aligned = np.full_like(rgb0,np.nan)
    folds = []
    group = (y//24)%2
    for j in range(2):
        tr = (tag==0)&(group!=j)&(y%24>=4)&(y%24<20)
        te = group==j
        if tr.sum()<200:
            folds.append(dict(training_n=int(tr.sum()),fit=False))
            continue
        g,h = fit(rgb0[tr],rgb1[tr])
        aligned[te] = np.clip(rgb1[te]*g+h,0,255)
        folds.append(dict(training_n=int(tr.sum()),fit=True,gain=g.round(4).tolist(),bias=h.round(3).tolist()))
    def score(mask):
        valid = mask&np.isfinite(aligned[:,0])
        before = abs(rgb0[valid]-rgb1[valid]).mean(1)
        after = abs(rgb0[valid]-aligned[valid]).mean(1)
        avg = lambda x:pole.rnd(x.mean()) if len(x) else None
        return dict(n=int(mask.sum()),scored=int(valid.sum()),mae=avg(before),corrected_mae=avg(after),
                    raw=stats(before),corrected=stats(after))
    return dict(folds=folds,static=score(tag==0),dynamic=score(tag>0),
                a3=score(tag==lr.na.gpu.NAMES["a3"]))


def run():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and
            sha(tri.__file__)=="a029d102e5e15bb3f67a904595ca20cc21b1623321f470603dcc08a75a3e67c3",
            "Unverified helper")
    route = lr.Route(ROOT/"lane_render01/tri_lane_change.json")
    frames = {i:{} for i in tri.RAWS}
    for k,cam in enumerate(tri.CAM):
        worker = tri.Rig(route,k,HERE)
        try:
            for i in frames:
                view = worker.query(i)
                v = route.views[i,"CAM_"+cam.upper()]
                photo = processed(png(v["image"],v["input_sha256"]["image"],size=NATIVE))
                geom = wx.geometry(view,lr.na.gpu.calibration(v)[1])
                frames[i][cam] = tri.SimpleNamespace(cam=cam,geom=geom,photo=photo,positions=worker.positions)
        finally:
            worker.rt.b = worker.backend
            if hasattr(worker.rt,"temp"):
                worker.rt.temp.close()
            del worker
            tri.gc.collect()
    rows = []
    for i,views in frames.items():
        for s in ("front_left","front_right"):
            for a,b in (("front",s),(s,"front")):
                row = compare(views[a],views[b])
                rows.append(dict(raw=i,donor=b,target=a,**row))
                print(i,b,a,row["static"]["mae"],row["static"]["corrected_mae"],
                      row["a3"]["mae"],row["a3"]["corrected_mae"])
    dest = HERE/"report.json"
    require(not dest.exists(),"Use fresh directory")
    report = dict(verified=True,recam=False,checkpoint=tri.MODEL,script_sha256=sha(__file__),
                  scope="Measured cameras only, alternate 24-row stripes, 4-row guard, dynamic excluded from fit",
                  rows=rows)
    dest.write_text(json.dumps(report,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    run()
