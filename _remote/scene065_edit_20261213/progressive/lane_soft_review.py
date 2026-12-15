"""Verify lane_soft.py and lane_soft_depth.py then encode synchronized review videos.

Use their CPU launch settings. For an independent release check on Windows
pass --check TRI_LANE_SOFT_JSON MEDIA_ROOT with FFmpeg on PATH.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

import lane_soft as s
import lane_soft_depth as depth
from lane_soft import CAM, CASE, PLAN, MODEL, HERE, NAMES, sha, require, read
import clips


def ranges(mask):
    delta = np.diff(np.r_[0,mask,0])
    return np.c_[np.flatnonzero(delta==1),np.flatnonzero(delta==-1)-1].tolist()


def describe(entries):
    result = {}
    for actor in depth.FOCUS:
        seq = [r["actors"][actor] for r in entries]
        result[actor] = {key:ranges([int(bool(a[key])) for a in seq]) for key in
                         ("in_view","visible","blocked","missing","asset_blocker","absent_depth")}
        result[actor]["fully_blocked"] = ranges([a["in_view"]>0 and not a["visible"] for a in seq])
        result[actor]["total"] = {key:sum(a[key] for a in seq) for key in
                                  ("in_view","visible","blocked","core","weak","hit","beyond")}
    return result


def diagnostic(view):
    a,b = view["road"]["initial"],view["road"]["corrected"]
    require(a["supported"] == b["supported"], "Changed road support")
    if a["supported"] < 100:
        return None
    return [a["depth_abs_p50_p90_m"][0],b["depth_abs_p50_p90_m"][0]]


def road_stats(samples,indices):
    usable = [(i,diagnostic(samples[i])) for i in indices]
    values = np.array([pair for i,pair in usable if pair is not None])
    count = len(values)
    if not count:
        return dict(count=0)
    return dict(count=count,initial_m=round(float(np.median(values[:,0])),4),
                corrected_m=round(float(np.median(values[:,1])),4),
                improved=int(np.sum(values[:,1]<values[:,0])),
                worsening=[i for i,pair in usable if pair is not None and pair[1]>pair[0]])


def verify_media(report,root):
    exe = clips.ffmpeg_path()
    require(report["verified"] and report["cpu_replay_verified"] and report["plan_sha256"] == PLAN
            and report["checkpoint"] == MODEL and report["case"] == CASE and report["frames"] == 199
            and report["cameras"] == list(CAM) and report["fps"] == 10
            and [r["raw"] for r in report["rows"]] == list(range(199)) and
            all([v["camera"] for v in r["views"]] == list(CAM) for r in report["rows"]),
            "Bad release")
    for cam in CAM:
        item = report["videos"][cam]
        require(item["file"] == f"lane/soft_{cam}.mp4" and item["frames"] == 199 and
                item["fps"] == 10 and (item["width"],item["height"]) == (480,320), "Wrong video")
        file = root/item["file"]
        require(sha(file) == item["sha256"] and file.stat().st_size == item["bytes"], "Media changed")
        decoded = clips.decode(exe,file,480)
        require(all(decoded[k] == item[k] for k in decoded), "Decode failed")
        print("Decoded",cam,199,decoded["decoded_rgb_sha256"],flush=True)


def compact(actor,a):
    require(a["in_view"] == a["visible"] + a["blocked"] and a["visible"] >= a["core"]
            and a["core"] >= a["weak"]+a["hit"]+a["beyond"] and
            (actor not in NAMES) == (a["owner_px"] is None), "Visibility inconsistency")
    # Keep strict high-coverage penetration and incomplete-asset alarms
    # separate. Very low rendered opacity is not a depth measurement.
    strong = a["core"]-a["weak"]
    a["asset_blocker"] = actor not in NAMES and a["core"] >= 20
    a["absent_depth"] = bool(a["asset_blocker"] and strong >= 20 and
                             a["beyond"] >= .7*strong and a["hit"] <= .1*strong)
    if actor not in NAMES:
        return a
    return {k:a[k] for k in ("in_view","visible","core","owner_px","hit","beyond","missing")}


def release():
    s.cpu_only()
    route = s.load()
    native = read(HERE/"native.json")
    replay = read(HERE/"depth.json")
    binding = read(HERE/"binding.json")
    require(sha(HERE/"native.json") == replay["native_sha256"] and
            sha(depth.__file__) == replay["source_sha256"] and replay["replayed"] == 597
            and sha(HERE/"binding.json") == native["binding"] and sha(s.__file__) == binding["script"]
            and binding["plan_sha256"] == PLAN and binding["checkpoint"] == MODEL, "Changed capture")
    checks = {(v["raw"],v["camera"]):v for v in replay["rows"]}
    require(len(checks)==597, "Incomplete evidence")
    media = HERE/"review/media/lane"
    media.mkdir(parents=True,exist_ok=False)
    exe = clips.ffmpeg_path()
    rows = [dict(raw=i,timestamp_us=route.frames[i]["timestamp_us"],views=[]) for i in range(199)]
    actors = {key:{} for key in depth.FOCUS}
    scores = {}
    videos = {}
    for cam in CAM:
        raw = []
        tests = []
        files = []
        previous = None
        source_hash = hashlib.sha256()
        for i,row in enumerate(rows):
            img,owner,path = s.files(HERE/"native"/cam,i)
            v = read(path)
            proof = checks[i,cam]
            require(sha(path)==native["receipts"][cam][i] and v["raw"]==i and v["camera"]==cam
                    and v["timestamp_us"]==row["timestamp_us"] and sha(owner)==v["owner_sha256"]
                    and sha(img)==v["sha256"] and v["restored"] == (i in s.RESTORE)
                    and v["actor_camera_error"]<1e-8 and proof["pose_error"]<1e-8
                    and v["calibration"]["mae"]<.12 and v["calibration"]["p999"]<=6, "Broken evidence")
            with Image.open(img) as im:
                rgb = np.array(im)
            require(la_hash(rgb)==v["rgb_sha256"], "Wrong frame")
            source_hash.update(rgb.tobytes())
            mae = None if previous is None else round(float(abs(previous.astype(np.int16)-rgb).mean()),4)
            previous = rgb
            files.append((img,v["sha256"]))
            raw.append(v)
            tests.append(proof)
            items = {key:compact(key,a) for key,a in proof["actors"].items()}
            row["views"].append(dict(camera=cam,road=v["road"],actors=items,temporal_mae=mae))
        ranges_by_actor = describe(tests)
        for name,spans in ranges_by_actor.items():
            actors[name][cam] = spans
        views = [r["views"][-1] for r in rows]
        temporal = [v["temporal_mae"] for v in views[1:]]
        scores[cam] = dict(road=road_stats(views,range(199)),road_after50=road_stats(views,range(50,199)),
            sparse_raw=[i for i,v in enumerate(views) if diagnostic(v) is None],
            adjacent_mae_median_p95_max=np.percentile(temporal,[50,95,100]).round(4).tolist(),
            adjacent_peak_raw=int(np.argmax(temporal)+1),
            max_replay_mae=max(r["calibration"]["mae"] for r in raw),
            max_replay_p999=max(r["calibration"]["p999"] for r in raw),
            max_pose_error=max(r["pose_error"] for r in tests),
            max_actor_camera_error=max(r["actor_camera_error"] for r in raw),
            max_rig_error=max(route.states[CASE,i][2] for i in range(199)),
            restores=sum(r["restored"] for r in raw),
            changed_owner_pixels=sum(r["owner_diff"] for r in raw),
            union_owner_pixels=sum(r["owner_union"] for r in raw))
        video = clips.encode(exe,media,"soft_"+cam,[cam],{cam:files})
        require(video["input_rgb_sha256"]==[source_hash.hexdigest()], "Video order")
        video.update(file="lane/"+video["file"],camera=cam,case=CASE)
        videos[cam]=video
    blockers = [name for name,d in actors.items() if any(entry["asset_blocker"] for entry in d.values())]
    report = dict(schema="scene065.lane_soft.v1", verified=True, cpu_replay_verified=True,
        camera_fingerprint=route.fp, frames=199, cameras=list(CAM), case=CASE, fps=10, checkpoint=MODEL,
        plan_sha256=PLAN, binding_sha256=native["binding"], native_sha256=replay["native_sha256"],
        depth_sha256=sha(HERE/"depth.json"), renderer_sha256=binding["script"], review_sha256=sha(__file__),
        depth_script_sha256=replay["source_sha256"], encoder_sha256=sha(clips.__file__),
        cpu_affinity=binding["cpu_affinity"], videos=videos, rows=rows, gpu_queries=0, recam_queries=0,
        training=0, appearance_pass=None, missing_actor_blocker=bool(blockers), closed_loop_approved=False,
        summary=dict(actor_ranges=actors, cameras=scores, blocking_actors=blockers),
        catalog={k:dict(track_id=depth.CATALOG["aliases"][k],independent_asset=k in NAMES) for k in depth.FOCUS},
        definitions=dict(visible="Nearest observed 3D box along a 4-pixel grid ray. Static blockers unknown.",
            clock="Map boxes at original raw time. Calibrated exposure poses, no box retiming.",
            blocked="Rays with a nearer observed box. Includes partial occlusion.",
            core="Visible rays also intersecting the box reduced to 80% on each axis.",
            weak="Core pixels with alpha below 0.8, excluded from hit and beyond.",
            hit="Opaque core rendered camera-z inside the original box.",
            beyond="Opaque core rendered camera-z > 1 metre beyond the box exit.",
            missing="At least 20 core rays, >=70% beyond, <=10% hits, <=5% owner matches.",
            asset_blocker="No independent asset and at least 20 core rays in this camera.",
            absent_depth="Asset blocker with >=20 nonweak rays, >=70% beyond and <=10% hit among nonweak.",
            road="Same static LiDAR support before and after station alignment. Aggregate frame medians "
                 "only where supported >=100. Raw values retained for all samples.",
            verified="Native CPU provenance, 597 independent RGB and owner replays, encoded clocks and decoding."))
    verify_media(report,media.parent)
    h = s.put(HERE/"review/tri_lane_soft.json",report)
    print("Release",h,blockers,flush=True)


def la_hash(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",nargs=2,type=Path)
    args = parser.parse_args()
    if args.check:
        verify_media(read(args.check[0]),args.check[1])
    else:
        release()
