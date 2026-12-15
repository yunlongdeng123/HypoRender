"""Sparse cross-camera colour transfer on physically corresponding 35K rays.

Run with -Bu in lateral_warp_tri01 under progressive. This read-only CPU
experiment does not feed any pair, source release or observation interface.
"""
import gc
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"lateral_warp02"),str(ROOT/"lateral_warp01"),str(ROOT)]
import lateral_warp_source as producer
import lateral_warp as wx
from lateral_warp import (PIN, MODEL, NATIVE, SCALE, lr, surf, pole, motion, processed,
                          digest, sha, png, require, read, stats, fraction)
from tri_observation import CAM, Scene
from lateral_eval import baseline

CASES = ("right025","right05","left05")
RAWS = (39,58,77,96)
NAMES = {v:k for k,v in lr.na.gpu.NAMES.items()}
NAMES.update({0:"static",-1:"shaft"})


class Rig(lr.TimedRig):
    def render(self,D,motion,removed):
        self.positions = {int(tag):motion.get(int(tag),np.eye(4)) for tag in self.rt.data["tags"]
                          if int(tag) not in removed}
        return super().render(D,motion,removed)


def bind(scene,route,worker,k,raw,pair,native,rec,repair,cyl,released):
    cam,case = CAM[k],scene.case
    calib = scene.calibration(raw,cam,rec)
    v = scene.photos[raw,cam]
    key = f"raw{raw:03d}"
    path = native/key
    require(pair["raw"]==raw and pair["camera"]=="CAM_"+cam.upper() and rec==read(path/"receipt.json")
            and abs(pair["source_timestamp_s"]-calib["exposure_timestamp_s"])<1e-7,"Physical exposure")
    photo = pole.pixels(pair["source"])
    require(np.array_equal(photo,processed(png(v["image"],v["input_sha256"]["image"],size=NATIVE))),
            "Measured exposure bytes")
    D = lr.translation(rec["edit"]["ego_delta"])
    same = bool(np.linalg.norm(D[:3,3])<1e-8)
    require(same==(raw==96) and np.allclose(D@route.original[raw][k],calib["T_map_camera"],
                                           rtol=0,atol=1e-8),"Pose")
    route.states[case,raw] = D@route.original[raw],D,0.
    a,b = worker.query(raw),worker.query(raw,case)
    require(a["actors"]==b["actors"] and a["shadow"]==b["shadow"],"Traffic edit")
    images = []
    for key,cpu,owner in (("base",a,"base_owner"),("native",b,"owner")):
        image = png(path/(key+".png"),rec["files"][key+".png"],size=NATIVE)
        labels = png(path/(owner+".png"),rec["files"][owner+".png"],True,NATIVE)
        e = abs(image.astype(float)-cpu["rgb"])
        require(e.mean()<.12 and np.percentile(e,99.9)<=6 and np.mean(labels!=cpu["owner"])<.005,
                "CPU geometry or colour drift")
        images.append(processed(image))
    base,target = images
    require(np.array_equal(base,pole.pixels(pair["condition"])),"Logging baseline")
    condition = target
    if case=="right025" and k==0:
        require(repair["native_sha256"]==rec["files"]["native.png"],"Surface owner")
        condition = processed(png(repair["path"],repair["sha256"],size=NATIVE))
    cyl = cyl if k==0 and raw==58 else None
    iso = wx.foreground(worker.backend,np.array(cyl["axis"])) if cyl else None
    T = lr.na.gpu.calibration(v)[1]
    src,dst = [wx.geometry(view,t,worker.backend,cyl,iso) for view,t in ((a,T),(b,D@T))]
    del iso
    if same:
        rgb,mask = photo,np.ones(photo.shape[:2],bool)
        metrics = dict(photo_fraction=1.,zero_source_sha256=pair["source"]["sha256"])
    else:
        blank = np.zeros_like(a["rgb"])
        _,_,support,forward,_ = wx.warp(src,dst,blank,blank)
        rgb,mask,metrics = producer.direct(src,dst,photo,condition,support)
        require(sha(v["depth"])==v["input_sha256"]["depth"],"LiDAR")
        with np.load(v["depth"],allow_pickle=False) as lidar:
            metrics["lidar_px"],metrics["measured_motion"]=wx.lidar_residual(
                lidar["depth"],src,dst,forward,support,photo,rgb,mask)
    require(np.array_equal(rgb[~mask],condition[~mask]) and (not same or np.array_equal(rgb,photo)),
            "Changed unsupported or original pixel")
    if case=="right025" and k==0:
        require(np.array_equal(rgb,pole.pixels(released["source"])),"Warp02 changed")
    flow = motion.evaluate(base,target,photo,rgb,cam,raw)
    flow.pop("pole")
    moving = ((dst.owner==0)&dst.valid) if not same else dst.valid
    projected,_=wx.project(wx.XY,dst.z,dst.K,np.linalg.inv(src.T)@dst.T)
    dx=(wx.XY[...,0]-projected[...,0])*SCALE[0]
    metrics.update(native_motion=flow,expected_dx_px=stats(dx[moving]),zero=same,
                   exposure_ms=pole.rnd(calib["exposure_offset_ms"]),
                   photo_sha256=pair["source"]["sha256"],image_sha256=digest(rgb.tobytes()))
    return SimpleNamespace(cam=cam,photo=photo,src=src,dst=dst,positions=worker.positions,
                           rgb=rgb,mask=mask,native=condition,metrics=metrics,same=same)


def subpixel(a,uv):
    # cv2.remap limits either dimension to 32766 pixels.
    return np.concatenate([surf.interp(a,x,cv2.INTER_LINEAR) for x in np.array_split(uv,1+len(uv)//30000)])


def canvas(uv):
    return (uv+.5)*SCALE-[.5,38.5]


def ray_pairs(a,b,donor):
    """Project A target rays to B. Compensate moving actors between exposures."""
    one,two = a.dst,(b.src if donor else b.dst)
    x0,x1 = (0,121) if CAM.index(b.cam)<CAM.index(a.cam) else (359,480)
    y,x = np.nonzero(one.valid & (wx.X>=x0)&(wx.X<x1)&(wx.Y>=24)&(wx.Y<=295))
    tag = one.owner[y,x]
    xyz = surf.xyz_at(one.K,np.column_stack([x,y]),one.z[y,x])
    moves = {}
    q = np.zeros_like(xyz)
    for t in np.unique(tag):
        valid = tag==t
        if t>0 and (t not in a.positions or t not in b.positions):
            continue
        motion_delta = np.eye(4) if t<=0 else b.positions[t]@np.linalg.inv(a.positions[t])
        M = np.linalg.inv(two.T)@motion_delta@one.T
        q[valid] = surf.tx(M,xyz[valid])
        moves[t] = M
    q[q[:,2]<=.2,2] = .1
    uv = surf.proj(two.K,q)
    ok = ((q[:,2]>.5)&(uv[:,0]>=1)&(uv[:,0]<478)&(uv[:,1]>=24)&(uv[:,1]<=295))
    x,y,tag,q,uv = (item[ok] for item in (x,y,tag,q,uv))
    if not len(x):
        return None
    known = np.ones(len(x),bool)
    same = known.copy()
    consistent = known.copy()
    for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
        sx,sy=(np.floor(uv).astype(int)+[dx,dy]).T
        known &= two.valid[sy,sx]
        same &= two.owner[sy,sx]==tag
        consistent &= abs(two.z[sy,sx]-q[:,2])<.2+.032*q[:,2]
    sample = subpixel(two.z,uv)
    ref = surf.xyz_at(two.K,uv,sample)
    cycle = np.full(len(x),np.inf)
    for t,M in moves.items():
        valid = (tag==t)&known&same&consistent
        if np.any(valid):
            reproj = surf.proj(one.K,surf.tx(np.linalg.inv(M),ref[valid]))
            cycle[valid] = np.linalg.norm((reproj-np.column_stack([x[valid],y[valid]]))*SCALE,axis=1)
    vu = canvas(np.column_stack([x,y]))
    other = canvas(uv)
    supported = cycle<.90
    covered = subpixel(a.mask.astype("f"),vu)
    own = covered>.999
    if not donor:
        own &= subpixel(b.mask.astype("f"),other)>.999
    def residual(i,j):
        return np.mean(abs(subpixel(i,vu).astype(float)-subpixel(j,other)),axis=1)
    transfer = residual(a.rgb,b.photo if donor else b.rgb)
    before = residual(a.native,b.native) if not donor else None
    def describe(region):
        co = region&supported
        measured = co&own
        missing = co&(covered==0)
        entry = dict(projected=int(region.sum()),co_visible=int(co.sum()),
            unknown=int((region&~known).sum()),owner_disagree=int((region&known&~same).sum()),
            closer_occluder=int((region&known&(sample<q[:,2]-.2-.032*q[:,2])).sum()),
            cycle_px=stats(cycle[co]),photo_mae=fraction(transfer,measured),
            photo_only=stats(transfer[measured]))
        if donor:
            entry.update(cross_fill_rays=0 if a.same else int(missing.sum()),
                         difference_from_fallback=fraction(transfer,missing))
        else:
            entry.update(native_mae=fraction(before,measured),all_mae=fraction(transfer,co))
        return entry
    out = dict(all=describe(tag>=-1),static=describe(tag<=0),
               actors={NAMES[t]:describe(tag==t) for t in np.unique(tag) if t>0})
    if donor and not a.same:
        # Actually transfer neighbour colours at disjoint rejected rays.
        # This sparse ablation is never mixed back into a released frame.
        use = supported & (covered==0)
        xy = vu[use].round().astype(int)
        require(not a.mask[xy[:,1],xy[:,0]].any(),"Own source overwritten")
        own = a.rgb.copy()
        own[xy[:,1],xy[:,0]] = subpixel(b.photo,other)[use]
        out.update(transferred=int(use.sum()),changed=int(np.any(a.rgb!=own,axis=2).sum()),
                   sparse_rgb_sha256=digest(own.tobytes()))
    return out


def run(dest, cases, raws):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not dest.exists(),"Fresh CPU probe required")
    route = lr.Route(ROOT/"lane_render01/tri_lane_change.json")
    scene = {c:Scene(c) for c in cases}
    repair = read(ROOT/"lateral_surface01/right025/front_left/complete.json",PIN)
    release = read(ROOT/"lateral_warp02/right025/front_left/complete.json",
        "39cb598d8f8386f7dcb7596243b11e6b40207b252c6a58090b2975546e7b6d17")
    require(release["script_sha256"]==sha(producer.__file__) and release["probe_sha256"]==sha(wx.__file__),
            "Changed reprojection")
    cyl = read(repair["review"],repair["review_sha256"])["pole"]["rows"]["right025"][4]["cylinder"]
    data = {(c,i):{} for c in cases for i in raws}
    for k,cam in enumerate(CAM):
        pair = baseline(cam,0)[0]
        worker = Rig(route,k,HERE)
        try:
            for case in cases:
                folder = ROOT/"gpu_runs"/(case+"_full01")
                top = read(folder/"complete.json")
                require(top["verified"] and top["case"]==case and top["checkpoint"]==MODEL,"Root")
                native = folder/"native"/case/cam
                rows = read(native/"complete.json",top["receipts"][cam])["rows"]
                for i in raws:
                    view = bind(scene[case],route,worker,k,i,pair["rows"][i],native,rows[i],
                                repair["rows"][i],cyl,release["rows"][i])
                    data[case,i][cam]=view
                    print(case,i,cam,view.metrics["native_motion"]["retention"],flush=True)
        finally:
            worker.rt.b = worker.backend
            if hasattr(worker.rt,"temp"):
                worker.rt.temp.close()
            del worker
            gc.collect()
    rows = []
    for (case,i),views in data.items():
        common = np.stack([v.dst.T[:3,3]-v.src.T[:3,3] for v in views.values()])
        require(np.max(abs(common-scene[case].plan[i]["ego_delta_map_m"]))<1e-8,"Rig split")
        overlap = {}
        cross = {}
        for side in ("front_left","front_right"):
            overlap[side] = ray_pairs(views["front"],views[side],False)
            for a,b in (("front",side),(side,"front")):
                cross[b+"_to_"+a] = ray_pairs(views[a],views[b],True)
        rows.append(dict(case=case,raw=i,world_state_sha256=scene[case].state_sha[i],
                         cameras={cam:v.metrics for cam,v in views.items()},overlap=overlap,cross=cross))
    report = dict(checkpoint=MODEL,verified=True,recam=False,scope="CPU sparse rays, no full fusion or GT",
        cases=cases,raws=raws,angular_compensation="35K owner poses at camera exposure",
        cross_method="neighbour original photo to target ray, no transfer to zero-offset frames",
        script_sha256=sha(__file__) if Path(__file__).is_file() else None,rows=rows)
    dest.write_text(json.dumps(report,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    run(HERE/"report.json",CASES,RAWS)
