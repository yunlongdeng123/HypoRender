"""Read original-camera static LiDAR on AutoDL. Output aggregate counts, never depth.

The dynamic boxes were already removed. Only static foreground is assessed.
Use one BLAS thread. Camera and annotations refer to the logged path only.
Run under drivingeditor Python -B with no torch, checkpoint load or GPU query.
"""
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import resource
resource.setrlimit(resource.RLIMIT_AS, (145 * 1024**2, 145 * 1024**2))

import numpy as np

JOBS = Path("/root/autodl-tmp/_wsjob")
DATA = JOBS / "hugsim_alignment_20261206/data"
PINS = {
    "physics/map_tracks.json.gz": "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a",
    "actor_mapping.json": "5c2e1e3c9f84fa0f2513703f595a6857b667577a099cd433c63d98e2a4527fb1",
    "config_C.json": "241fa864663c620a47805b9c52a58cc1b9a8b5c98aa68e71ecddbc7a442ea32a",
    "receipt.json": "7b8532c97c30a49e11ef3ab6b1ae3ede54ef8358d02ef158290d4216bff5ee66",
    "prepare_lidar.py": "56b6feafb621c496ac666d9a899704cd557331947ba16710c2483bd54cc0a0b6",
}
CANON = "c77cb365ac601f84abeac68e127c2a37d14b69d05fcd6d65650109869e44aff8"
SIGNS = np.array(list(product((-1, 1), repeat=3)))


def verified(path, pin):
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != pin:
        raise ValueError("Unpinned asset " + str(path))
    return payload


def measure(b, K, T, origin, depth):
    # Raw annotation vs actual exposure, exactly the same convention as audit.py.
    center = np.array(b["xyz"])
    local = (center-origin) @ T
    if local[2] <= .2:
        return None
    x, y, z = K @ local
    if not (0 <= x/z < 480 and 38 <= y/z*555/320 < 518):
        return None
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    R = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    half = np.array(b["dimensions"])/2
    rays = ((SIGNS*half) @ R.T + (center-origin)) @ T @ K.T
    if rays[:,2].min() <= 0:
        return None
    uv = rays[:,:2]/rays[:,2:]
    left,top = np.maximum([0,22],np.floor(uv.min(axis=0)).astype(int))
    right,bottom = np.minimum([480,299], np.ceil(uv.max(axis=0)).astype(int))
    ys, xs = np.where(depth[top:bottom,left:right] > .2)
    xs += left
    ys += top
    d = depth[ys,xs]
    directions = np.column_stack([xs+.5,ys+.5,np.ones(len(xs))]) @ np.linalg.inv(K).T @ T.T @ R
    o = (origin-center) @ R
    with np.errstate(divide="ignore"):
        lo, hi = (-half-o)/directions, (half-o)/directions
    start=np.minimum(lo,hi).max(axis=1)
    end=np.maximum(lo,hi).min(axis=1)
    valid=(end>=start) & (start>0)
    near=valid & (d>=start-.35) & (d<=end+.35)
    return [int(valid.sum()),int((valid & (d<start-.35)).sum()),int(near.sum()),
            int((valid & (d>end+.35)).sum()),int((valid & (d>=start) & (d<=end)).sum())]


def main():
    multiview=JOBS/"s1_multiview_a9_20261204"
    verified(multiview/"code/prepare_lidar.py", PINS["prepare_lidar.py"])
    receipt=json.loads(verified(multiview/"data/lidar_fast/receipt.json", PINS["receipt.json"]))
    if receipt["dynamic_box_exclusion_margin_m"] != .2:
        raise ValueError("Unexpected LiDAR filtering")
    cfg=json.loads(verified(JOBS/"S1_front3_vehicle_box_only_20261210/config_C.json",PINS["config_C.json"]))
    views=json.loads(verified(cfg["front3_views"],cfg["front3_views_sha256"]))
    frames=json.loads(gzip.decompress(verified(DATA/"physics/map_tracks.json.gz",PINS["physics/map_tracks.json.gz"])))["frames"]
    owners=json.loads(verified(DATA/"actor_mapping.json",PINS["actor_mapping.json"]))
    names=json.loads((JOBS/"scene065_edit_20261213/metric/candidates.json").read_bytes())
    if sha256(json.dumps(names,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=CANON:
        raise ValueError("Changed candidate table")
    if set(cfg["dynamic_actor_ids"]) != set(owners["track_to_owner"].values()):
        raise ValueError("35K id mismatch")
    tags = {t:a for a,t in names["aliases"].items()}
    results={k:[] for k in names["aliases"]}
    for f in frames:
        for box in f["boxes"]:
            if box["type"]==2:
                results["pedestrian_"+str(box["track_index"]+1)] = []
    for v in views:
        i=v["raw"]
        camera=v["camera"][4:].lower()
        frame=frames[i]
        if v["frame_timestamp_us"]!=frame["timestamp_us"]:
            raise ValueError("Clock mismatch")
        with np.load(io.BytesIO(verified(v["depth"],v["input_sha256"]["depth"])), allow_pickle=False) as data:
            depth=data["depth"]
        if depth.shape != (320,480):
            raise ValueError("Unexpected geometry")
        T=np.array(v["T_source_world_from_camera"])
        for b in frame["boxes"]:
            tag="pedestrian_"+str(b["track_index"]+1) if b["type"]==2 else tags.get(b["track_id"])
            if tag not in results:
                continue
            stats=measure(b,np.array(v["K"]),T[:3,:3],T[:3,3],depth)
            if stats is not None:
                if sum(stats[1:4]) != stats[0]:
                    raise ValueError("Unpartitioned ray count")
                results[tag].append([i,camera,*stats])
    print(json.dumps(dict(pins=PINS,views_sha256=cfg["front3_views_sha256"],
                          depth=receipt["depth"], exclusion_margin_m=receipt["dynamic_box_exclusion_margin_m"],
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          usage="Logged static occluder check only. Box contents removed before projection.",
                          depth_maps_verified=len(views),columns=["raw","camera","measured_box_rays",
                          "in_front","within_0.35m","behind","strict_inside"],
                          samples=results),separators=(",",":")))


if __name__ == "__main__":
    main()
