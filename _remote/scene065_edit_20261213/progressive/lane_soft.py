"""199 synchronized native S1 35K triplets for the audited right_merge_soft path.

Place this script, lane_soft_review.py and tri_lane_search.json in a fresh
progressive/lane_soft01 next to lane_render01 and lane_anchor01. Run there
with the drivingeditor interpreter and no CUDA. The two workers own disjoint
raw ranges. Completed frame receipts are checked on a same-input restart.

  CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    taskset -c 88,89 nice -n 15 python -Bu lane_soft.py
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent/"lane_anchor01").is_dir() else HERE
sys.path.insert(0, str(ROOT/"lane_anchor01"))
import lane_anchor as la
from lane_render import (CAM, MODEL, NAMES, camera_poses, digest, edit_pose,
                         read, require, sha)


CASE = "right_merge_soft"
PLAN = "afac324673bb0023b0e232062a9a37566ed088f79dc10b5b92cb262b53dd3c89"
RESTORE = (0, 20, 35, 50, 55, 60, 69, 71, 72, 81, 99, 100, 114, 146, 162, 198)
RENDER = "cbe6b4b1273a9ce2e936afffb42f19b58f77adbca9c87560eddcac492d417ddf"
ANCHOR = "cc65c1329e6a98e871cc319b53ca467088f6843b7247f51af335e8d82268ebd5"


def put(path, record):
    raw = (json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.part")
        with tmp.open("xb") as f:
            f.write(raw)
        tmp.rename(path)
    require(path.read_bytes() == raw, "Changed receipt "+str(path))
    return sha(path)


def validate(plan, route):
    old = route.plan
    require(plan["schema"] == "scene065.lane_search.v1" and plan["frames"] == 199
            and not plan["removed_actors"] and not plan["other_actors_resimulated"]
            and all(plan[k] == old[k] for k in ("scene", "checkpoint", "tracks_sha256", "map",
                "catalog_sha256", "views_sha256", "road_sha256", "raw_clock"))
            and plan["physical_replay"]["raw_cameras"] == 597
            and plan["eligible"] > 0 and not plan["trials"][plan["selected"]]["reject"],
            "Physical plan changed")
    branch = plan["branches"][CASE]
    chart = plan["station_alignment"]["rows"]
    rows = branch["rows"]
    require(branch["probe_pass"] and branch["geometry_pass"] and branch["road"]["pass_limits"]
            and branch["collision"]["swept_lower_m"] > 0 and not branch["collision"]["raw_contact"]
            and [r["raw"] for r in rows] == [r["raw"] for r in chart] == list(range(199)),
            "Missing physical verification")
    route.plan = plan
    route.shifts = []
    for i,row in enumerate(rows):
        pose = edit_pose(route.ego[i], row)
        require(row["timestamp_us"] == route.frames[i]["timestamp_us"] and row["min_sat_m"] > 0
                and np.max(abs((pose @ [1.458,0.,.9,1.])[:2] - row["ego_center_xy_m"])) < 1e-7
                and abs(np.arctan2(pose[1,0],pose[0,0])-row["ego_yaw_rad"]) < 1e-9, "Bad vehicle state")
        route.states[CASE,i] = camera_poses(route.ego[i], pose, route.original[i], route.offsets[i], route.offsets[70])
        ref, shift = la.station(route, i, CASE)
        require(abs(ref-chart[i]["station_raw"]) < 1e-6 and
                np.max(abs(shift-chart[i]["model_chart_shift_m"])) < 1e-8, "Changed station")
        route.shifts.append(shift)
    return route


def load():
    path = HERE/"tri_lane_search.json"
    previous = ROOT/"lane_render01/tri_lane_change.json"
    require(sha(path) == PLAN and sha(la.lr.__file__) == RENDER and sha(la.__file__) == ANCHOR,
            "Changed code or route")
    plan = read(path)
    require(sha(previous) == plan["source_plan"] and sha(ROOT/"lane_anchor01/probe/tri_lane_anchor.json")
            == plan["station_alignment"]["source_sha256"], "Changed geometry controls")
    return validate(plan, la.lr.Route(previous))


def cpu_only():
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            1 <= len(os.sched_getaffinity(0)) <= 2 and HERE != ROOT, "Isolated CPU worker required")


def files(folder,i):
    return (folder/f"raw{i:03d}.png", folder/f"owner{i:03d}.png", folder/f"raw{i:03d}.json")


def body_mask(view):
    return np.where(view["alpha"] > .15, view["owner"], 0).astype(np.uint8)


def render(worker, points, folder, i, gold, pin):
    rt = la.lr.replay
    image, owners, receipt = files(folder,i)
    route, k = worker.route, worker.k
    require(sha(rt.REF/f"raw{i:03d}.png") == gold["frames"][i]["sha256"], "Changed baseline")
    if receipt.exists():
        row = read(receipt)
        require(row["binding"] == pin and row["camera"] == CAM[k] and row["raw"] == i
                and row["sha256"] == sha(image) and row["owner_sha256"] == sha(owners), "Resume mismatch")
        return sha(receipt)
    base = worker.query(i)
    cal = rt.delta(base["rgb"],rt.gold(i,k))
    require(cal["mae"] < .12 and cal["p999"] <= 6, f"Original replay failed {k} {i} {cal}")
    initial = worker.query(i,CASE)
    require(initial["actors"] == base["actors"] and base["shadow"] == initial["shadow"],
            "Changed logged traffic")
    worker.shift = route.shifts[i]
    target = worker.query(i,CASE)
    worker.shift = None
    require(target["exposure"] == base["exposure"] and
            worker.count == int(worker.rt.data["active"][i].sum()), "Changed actor roster")
    if i in RESTORE:
        restored = worker.query(i)
        require(all(np.array_equal(restored[key],base[key]) for key in
                    ("rgb","actors","owner","depth","shadow","alpha")), "Restore failed")
    changed = int(np.any(target["rgb"] != base["rgb"],axis=-1).sum())
    require((changed == 0) == (i == 0), "Missing edit or changed initial camera")
    mask = body_mask(target)
    q = body_mask(initial)
    row = dict(raw=i, camera=CAM[k], timestamp_us=route.frames[i]["timestamp_us"],
               binding=pin, exposure=target["exposure"], calibration=cal,
               pose_error=target["pose_error"], actor_camera_error=worker.residual,
               traffic_hash=digest(route.frames[i]["boxes"]), raw_actor_hash=base["actors"],
               active=worker.count, shadow_recomputed=target["shadow"] != base["shadow"],
               T_map_camera=target["T_map_camera"].tolist(), K=target["K"].tolist(),
               restored=i in RESTORE, road=la.compare(initial,target,points), changed_px=changed,
               owner_union=int(((mask!=0)|(q!=0)).sum()), owner_diff=int((mask!=q).sum()),
               rgb_sha256=la.pixels(target), sha256=rt.encode(target["rgb"],image),
               owner_sha256=rt.encode(mask,owners))
    return put(receipt,row)


def worker(start, stop, pin):
    cpu_only()
    rt = la.lr.replay
    route = load()
    points = la.lr.road_points(route)
    gold = read(rt.REF/"manifest.json")
    require(gold["sha256"] == MODEL and not gold["engineering"] and len(points) > 0, "Inputs")
    receipts = {}
    for k in (1,0,2):
        folder = HERE/"native"/CAM[k]
        folder.mkdir(exist_ok=True,parents=True)
        engine = la.StationRig(route,k,folder)
        rows = []
        for i in range(start,stop):
            rows.append(render(engine,points,folder,i,gold,pin))
            if (i-start)%10 == 0 or i == stop-1:
                print(time.strftime("%T"),CAM[k],i,start,stop,flush=True)
        if hasattr(engine.rt,"temp"):
            engine.rt.temp.close()
        engine.rt.b = engine.backend
        del engine
        receipts[CAM[k]] = rows
    return receipts


def run():
    cpu_only()
    start = time.monotonic()
    rt = la.lr.replay
    poses = rt.CHECKS/"poses.json"
    require(sha(poses) == la.lr.POSE_SHA and sha(rt.__file__) == la.lr.REPLAY_SHA, "Unverified runtime")
    meta = read(poses)
    require(meta["checkpoint"] == MODEL and meta["cameras"] == load().fp and
            all(sha(rt.cpu_backend.ANCHOR/name)==h for name,h in meta["assets"].items()), "Changed assets")
    binding = dict(case=CASE,plan_sha256=PLAN,checkpoint=MODEL,render=RENDER,anchor=ANCHOR,
                   script=sha(__file__),poses=sha(poses),replay=sha(rt.__file__),
                   cameras=list(CAM),frames=199,cpu_affinity=sorted(os.sched_getaffinity(0)))
    pin = put(HERE/"binding.json",binding)
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(worker,a,b,pin) for a,b in ((0,100),(100,199))]
        a,b = [job.result() for job in jobs]
    receipts = {cam:a[cam]+b[cam] for cam in CAM}
    for cam in CAM:
        for i,h in enumerate(receipts[cam]):
            require(sha(files(HERE/"native"/cam,i)[2]) == h, "Missing exposure")
    h = put(HERE/"native.json",dict(binding=pin,receipts=receipts,training=0,gpu_queries=0))
    print("Native complete",h,round(time.monotonic()-start,2),flush=True)


if __name__ == "__main__":
    run()
