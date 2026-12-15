"""Independent 199 x 3 CPU re-render and ray / oriented box visibility checks.

Run after lane_soft.py with identical CPU-only launch settings. Pixels sampled
on a 4 px lattice. Raw box poses are from map_tracks, no movement imputation.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

import numpy as np
from PIL import Image

import lane_soft as s
from lane_soft import CASE, CAM, NAMES, HERE, read, sha, require, digest, la
from scene import CATALOG


FOCUS = ("a28", "a0", "a4", "a9", "a17", "a20", "a3")
Y,X = np.mgrid[2:320:4,2:480:4].reshape(2,-1)
PIX = np.c_[X,Y,np.ones(len(Y))]
ALIASES = {v:k for k,v in CATALOG["aliases"].items()}
# The raw070 registry excludes three actors that enter later. Resolve the
# full lifetime owner table in both directions against the candidate IDs.
MAPPING = read(la.lr.na.DATA/"actor_mapping.json")
TAGS = {int(k):ALIASES[tid] for k,tid in MAPPING["owner_to_track"].items()}
require(all(MAPPING["track_to_owner"][CATALOG["aliases"][name]] == tag for tag,name in TAGS.items())
        and all(TAGS[tag] == name for name,tag in NAMES.items()) and
        all((name in TAGS.values()) == (name in NAMES) for name in FOCUS), "Changed candidate table")


def slab(origin, inv, half):
    a = (-half-origin)*inv
    b = (half-origin)*inv
    lo = np.maximum(.2,np.minimum(a,b).max(axis=1))
    hi = np.maximum(a,b).min(axis=1)
    return lo,hi


def physical(route,i,K,T):
    """Intersect all observed boxes before testing any actor's visibility."""
    rays = PIX @ np.linalg.inv(K).T @ T[:3,:3].T
    nearest = np.full(len(rays),np.inf)
    actor = np.full(len(rays),-1)
    masks = {}
    for idx,box in enumerate(route.frames[i]["boxes"]):
        tid = box["track_id"]
        require(box["type"] != 1 or tid in ALIASES, "Unmapped vehicle")
        name = ALIASES.get(tid, "other")
        p = np.asarray(box["xyz"]) + route.offsets[i]
        half = np.asarray(box["dimensions"])/2
        yaw = box["yaw"]
        c,d = np.cos(yaw),np.sin(yaw)
        R = np.array([[c,-d,0.],[d,c,0.],[0.,0.,1.]])
        center = (p-T[:3,3]) @ T[:3,:3]
        # Conservative frustum culling with a fully enclosing sphere.
        radius = np.linalg.norm(half)
        z = center[2] + radius
        if z <= .2 or abs(center[0]) > radius+.6*z or abs(center[1]) > radius+.45*z:
            continue
        origin = (T[:3,3]-p) @ R
        direction = rays @ R
        inv = 1/np.where(abs(direction)<1e-12, 1e-12, direction)
        lo,hi = slab(origin,inv,half)
        active = lo <= hi
        if not active.any():
            continue
        closer = active & (lo < nearest)
        actor[closer] = idx
        nearest[closer] = lo[closer]
        if name in FOCUS:
            a,b = slab(origin,inv,.8*half)
            masks[name] = idx,active,a<=b,lo,hi
    return masks,actor


def inspect(route,i,K,T,pixel_owner,depth,alpha):
    masks,nearest = physical(route,i,K,T)
    count = np.bincount(pixel_owner.ravel(),minlength=256)
    pixel = pixel_owner[Y,X]
    z,opaque = depth[Y,X],alpha[Y,X]>=.8
    out = {}
    for name in FOCUS:
        tag = NAMES.get(name)
        stats = dict(in_view=0,blocked=0,visible=0,core=0,hit=0,beyond=0,weak=0,
                     owner_px=int(count[tag]) if tag is not None else None,missing=False)
        if name in masks:
            idx,active,inner,lo,hi = masks[name]
            visible = nearest == idx
            core = inner & visible
            strong = opaque & core
            far = strong & (z > hi+1)
            hit = strong & (lo <= z) & (z <= hi)
            n = int(core.sum())
            owner_hits = int(np.sum(core & (pixel == tag))) if tag is not None else 0
            stats.update(in_view=int(active.sum()),visible=int(visible.sum()),
                         blocked=int(active.sum()-visible.sum()),core=n,hit=int(hit.sum()),
                         beyond=int(far.sum()),weak=int(n-strong.sum()),
                         before=int((strong & (z < lo-1)).sum()),
                         owner_core=owner_hits if tag is not None else None,
                         missing=bool(n>=20 and far.sum()>=.7*n and hit.sum()<=.1*n and owner_hits<=.05*n))
            if n:
                idxs,counts = np.unique(pixel[core],return_counts=True)
                labels = TAGS.copy()
                labels[0] = "static_or_weak"
                stats["owners"] = {labels[int(k)]:int(v) for k,v in zip(idxs,counts)}
                stats["box_z_m"] = np.round([np.median(lo[core]),np.median(hi[core])],3).tolist()
                stats["depth_m"] = round(float(np.median(z[strong])),3) if strong.any() else None
        out[name] = stats
    return out


def check_camera(route,i,k,r):
    """Recompose each exposure about the rear-axle pivot, separately from rendering."""
    row = route.plan["branches"][CASE]["rows"][i]
    frame = route.views[i,la.lr.na.g.CAMS[k]]
    require(r["raw"] == i and r["camera"] == CAM[k] and r["timestamp_us"] == row["timestamp_us"]
            == frame["frame_timestamp_us"] and r["exposure"] == frame["model_timestamp"]
            and r["traffic_hash"] == digest(route.frames[i]["boxes"]), "Exposure clock or traffic")
    angle = row["ego_delta_yaw_rad"]
    c,d = np.cos(angle),np.sin(angle)
    R = np.array([[c,-d,0.],[d,c,0.],[0.,0.,1.]])
    src = np.array(frame["T_source_world_from_camera"])
    axle = np.array(route.frames[i]["ego"])[:3,3]
    T = np.eye(4)
    T[:3,:3] = R @ src[:3,:3]
    T[:3,3] = axle + route.offsets[i] + row["ego_delta_map_m"] + R @ (src[:3,3]-axle)
    K = np.array(frame["K"])
    K[:2,2] -= .5
    error = float(np.max(abs(T-r["T_map_camera"])))
    require(error<1e-8 and r["actor_camera_error"]<1e-8 and r["pose_error"]<.001
            and np.array_equal(K,r["K"]), "Camera drift")
    return K,T,error


def worker(start,stop):
    s.cpu_only()
    route = s.load()
    native = read(HERE/"native.json")
    require(native["binding"] == sha(HERE/"binding.json") and
            read(HERE/"binding.json")["script"] == sha(s.__file__), "Changed renderer")
    points = la.lr.road_points(route)
    rows = []
    for k,name in enumerate(CAM):
        folder = HERE/"native"/name
        engine = la.StationRig(route,k,folder)
        require(set(engine.rt.data["tags"]) == set(TAGS), "Unknown 35K tag")
        for i in range(start,stop):
            image,owners,path = s.files(folder,i)
            r = read(path)
            require(r["binding"] == native["binding"] and sha(path) == native["receipts"][name][i]
                    and r["sha256"] == sha(image) and r["owner_sha256"] == sha(owners), "Changed exposure")
            K,T,error = check_camera(route,i,k,r)
            engine.shift = route.shifts[i]
            view = engine.query(i,CASE)
            mask = s.body_mask(view)
            with Image.open(owners) as ids, Image.open(image) as rgb:
                require(np.array_equal(mask,np.asarray(ids)) and np.array_equal(view["rgb"],np.asarray(rgb))
                        and la.pixels(view) == r["rgb_sha256"] and engine.count == r["active"],
                        "Cold CPU replay mismatch")
            if i in s.RESTORE:
                engine.shift = None
                initial = engine.query(i,CASE)
                require(la.compare(initial,view,points) == r["road"], "Common support mismatch")
            actors = inspect(route,i,K,T,mask,view["depth"],view["alpha"])
            rows.append(dict(raw=i,camera=name,actors=actors,pose_error=error))
            if i%20==0:
                print(time.strftime("%T"),name,i,"a28",actors["a28"],flush=True)
        if hasattr(engine.rt,"temp"):
            engine.rt.temp.close()
        engine.rt.b = engine.backend
        del engine
    return rows


def run():
    s.cpu_only()
    begin=time.monotonic()
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(worker,a,b) for a,b in ((0,100),(100,199))]
        rows = [r for job in tasks for r in job.result()]
    require(len(rows) == len({(r["raw"],r["camera"]) for r in rows}) == 597, "Incomplete triplets")
    report = dict(native_sha256=sha(HERE/"native.json"),source_sha256=sha(__file__),
                  replayed=len(rows),rows=rows,elapsed_s=round(time.monotonic()-begin,3))
    print("Depth verified",s.put(HERE/"depth.json",report),report["elapsed_s"])


if __name__ == "__main__":
    run()
