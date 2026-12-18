"""Screen existing same-pose outputs. Physical tracks are read-only.

The source of every proposed region is an annotated 3-D box and calibration.
Detector output can request a review but cannot create or remove a track.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np
import keep_probe as k

HERE = Path(__file__).resolve().parent
COVERAGE = HERE.parent/"coverage"
CAMS = tuple(c[4:].lower() for c in k.CAMS)
spec = importlib.util.spec_from_file_location("scene065_coverage", COVERAGE/"audit.py")
geo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geo)


def track_inputs(workspace):
    paths = {n:workspace/geo.PINS[n][0] for n in ("tracks","views")}
    for n,p in paths.items():
        k.require(k.sha(p)==geo.PINS[n][1], "changed "+n)
    world = json.loads(gzip.decompress(paths["tracks"].read_bytes()))
    views = {(v["raw"],v["camera"][4:].lower()):v for v in k.read(paths["views"])}
    lidar = k.read(COVERAGE/"lidar_counts.json")
    k.require(lidar["depth_maps_verified"]==597 and lidar["pins"]["physics/map_tracks.json.gz"]==
              geo.PINS["tracks"][1] and lidar["columns"]==[
              "raw","camera","measured_box_rays","in_front","within_0.35m","behind","strict_inside"],
              "depth support")
    return world,views,lidar["samples"]


def footprint(box,view):
    cs,sn = np.cos(box["yaw"]),np.sin(box["yaw"])
    axes = np.array([[cs,-sn,0],[sn,cs,0],[0,0,1.]])
    local = np.array(list(product((-1.,1.),repeat=3)))*np.asarray(box["dimensions"])/2
    corners = local@axes.T+box["xyz"]
    _,points,_ = geo.uv(corners,view,np.zeros(3))
    lo,hi = np.floor(points.min(axis=0)),np.ceil(points.max(axis=0))
    return np.r_[np.maximum(lo,[0,0]),np.minimum(hi,[831,479])].astype(int).tolist()


def person_at(box,centres):
    # Detection coordinates are measured on 480x320 with native intrinsics.
    # Return a tentative match to a projected centre, never a presence label.
    cam,label,_,x0,y0,x1,y1 = box
    if cam>=3 or label!=1:
        return []
    found = []
    for t in centres:
        if t["camera"]!=CAMS[cam]:
            continue
        x,y = (np.asarray(t["centre_px"])+[.5,38.5])/[832/480,555/320]
        if x0<=x<=x1 and y0<=y<=y1:
            found.append(t["name"])
    return found


def protect(row,world,views,lidar):
    i = row["raw"]
    f = world["frames"][i]
    boxes = f["boxes"]
    xyz = np.array([b["xyz"] for b in boxes])
    yaw = np.array([b["yaw"] for b in boxes])
    half = np.array([b["dimensions"] for b in boxes])/2
    candidates = []
    for j,c in enumerate(CAMS):
        v = views[i,c]
        calibration = k.digest(np.asarray(v["T_source_world_from_camera"],"<f8").tobytes()+
                               np.asarray(v["K"],"<f8").tobytes())
        record = row["views"][j]
        k.require(record["camera"]==k.CAMS[j] and v["frame_timestamp_us"]==f["timestamp_us"] and
                  record["timestamp_s"]==v["timestamp_s"] and record["calibration"]==calibration,
                  "image or exposure mismatch")
        origin,xy,inside = geo.uv(xyz,v,np.zeros(3))
        blocked = geo.blocked_by(xyz,yaw,half,origin)
        for n,b in enumerate(boxes):
            if b["type"]!=2 or not inside[n]:
                continue
            tag = "pedestrian_"+str(world["track_indices"][b["track_id"]]+1)
            samples = [t[2:6] for t in lidar[tag] if t[:2]==[i,c]]
            k.require(len(samples)<=1, "duplicate depth observation")
            rays = samples[0] if samples else [0,0,0,0]
            k.require(sum(rays[1:])==rays[0], "depth observation mismatch")
            candidates.append(dict(name=tag,track_id=b["track_id"],camera=c,
                                   centre_px=xy[n].round(2).tolist(),box_px=footprint(b,v),
                                   centre_blocked_by_label=bool(blocked[n].any()),
                                   static_rays=rays,possible_object=True))
    unassigned = []
    for branch,obs in row["observations"].items():
        detected = set()
        for box in obs["detections"]:
            if box[0]>=3 or box[1]!=1:
                continue
            ids = person_at(box,candidates)
            if len(ids)==1:
                detected.add((ids[0],CAMS[box[0]]))
            else:
                unassigned.append(dict(branch=branch,camera=CAMS[box[0]],confidence=round(box[2],3)))
        for t in candidates:
            t.setdefault("matched",{})[branch]=(t["name"],t["camera"]) in detected
    for t in candidates:
        t["review"] = ("occlusion" if t["centre_blocked_by_label"] else
                       "identity" if t["matched"]["real"] else "reference_blind_spot")
        # Do not use a blocked centre to assert that the whole body is hidden.
        t["allow_pseudo_label"] = False
    return candidates,unassigned


def decide(real_pair,generated_pair,candidates,unassigned):
    flags = [k for k in ("missing","added","speed_abs_mps","reason_changed") if generated_pair[k]>real_pair[k]]
    if flags:
        return "reject_task_regression",flags
    if (candidates or unassigned or generated_pair["person_unmatched"] or
            not generated_pair["reference"] or generated_pair["reference_degraded"]):
        return "unknown_review_visibility",[]
    return "candidate_for_review",[]


def summarize(workspace):
    world,views,lidar = track_inputs(workspace)
    doc = k.read(HERE/"four.json")
    k.require(doc["same_pose"] and doc["checkpoint"]==k.MODEL and doc["world_writes"]==0 and
              doc["network"]["weights"]==k.WEIGHTS and doc["follow"]==k.POLICY and
              doc["stage"]=="four" and [r["raw"] for r in doc["rows"]]==k.FOUR,
              "unexpected source")
    rows = []
    for r in doc["rows"]:
        obs = r["observations"]
        checks = {b:k.compare(obs["real"],obs[b]) for b in ("native","recam")}
        k.require(checks==r["checks"] and r["reset"],"changed detector replay")
        people,unassigned = protect(r,world,views,lidar)
        decision,flags = decide(checks["native"],checks["recam"],people,unassigned)
        rows.append(dict(raw=r["raw"],decision=decision,regression=flags,
                         reference_detections=checks["recam"]["reference"],
                         matches=[checks[b]["matched"] for b in ("native","recam")],
                         extra_detections=[checks[b]["added"] for b in ("native","recam")],
                         action="拒绝整帧替换，行人区域单独核查" if decision.startswith("reject")
                                else "保留并复核可见性" if decision.startswith("unknown") else "待几何复核",
                         speed_mps=[round(obs[b]["policy"]["target_mps"],4) for b in k.BRANCHES],
                         speed_error_mps=[round(checks[b]["speed_abs_mps"],4) for b in ("native","recam")],
                         protected=people,unassigned_person_detections=unassigned))
    return dict(scope="Original poses only, four independent cold starts, 35K vs unedited real-conditioned ReCam",
                source=k.sha(HERE/"four.json"),scene="waymo-val-065",checkpoint=k.MODEL,
                scene_inputs={n:geo.PINS[n][1] for n in ("tracks","views")},
                lidar=k.digest(json.dumps(lidar,sort_keys=True,separators=(",",":")).encode()),
                branch_order=["native","recam"],speed_order=list(k.BRANCHES),
                coordinates="832x480 projected 3D box bounds, inclusive. Region for review only.",
                ray_order=["all","in_front","near","behind"],
                policy="Reject if any task component worsens vs 35K. Hold projected people for independent review. No automatic release.",
                rows=rows,summary=dict(reject=sum(r["decision"]=="reject_task_regression" for r in rows),
                     unknown=sum(r["decision"]=="unknown_review_visibility" for r in rows),
                     candidate=sum(r["decision"]=="candidate_for_review" for r in rows),
                     speed_mae_mps=[round(mean(x["checks"][b]["speed_abs_mps"] for x in doc["rows"]),5)
                                    for b in ("native","recam")]),
                recommendation="不批准整帧替换。保护行人投影区域并复核遮挡与身份，分别检查跟车目标速度回退和区域外观。",
                world_writes=0,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workspace",type=Path,default=HERE.parents[2])
    parser.add_argument("--out",type=Path,default=HERE/"task_screen.json")
    a=parser.parse_args()
    report=summarize(a.workspace)
    if a.out.exists():
        old=k.read(a.out)
        if old!=report:
            k.require(old["source"]==report["source"] and a.out.resolve()==HERE/"task_screen.json",
                      "different source or destination")
            with a.out.open("w",encoding="utf8") as f:
                json.dump(report,f,ensure_ascii=False,indent=1,allow_nan=False)
    else:
        k.require(a.out.resolve().parent==HERE, "write only beside this script")
        with a.out.open("x",encoding="utf8") as f:
            json.dump(report,f,ensure_ascii=False,indent=1,allow_nan=False)
    print(report["summary"])
