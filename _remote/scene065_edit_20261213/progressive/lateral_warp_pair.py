"""Read-only ReCam pair adapter. Only the RGB source changes.

The stored source_T and same_pose always denote the original physical
exposure. The aligned image is on the target raster. No capture timestamps,
camera poses, 35K condition images or auxiliary offsets change.
"""
import json
from pathlib import Path

import numpy as np
import lateral_pairs
import lateral_surface_queue
from tri_observation import CANVAS, MODEL, digest, png, proof, read, require, sha

HERE = Path(__file__).resolve().parent
CASE, CAM = "right025", "front_left"
METHOD, ROUTE = "warp_to_surface_35k", "scene065_lateral_warp_v1"
WARP_SHA = "39cb598d8f8386f7dcb7596243b11e6b40207b252c6a58090b2975546e7b6d17"


def warp_pair(st, files=False):
    """Return the original surface pair with pinned, pose-aligned sources."""
    require(type(st) is int and st in (0,78) and type(files) is bool and __debug__,"Window or verification")
    original = HERE/"lateral_surface02"/CASE/CAM
    base = HERE/"lateral_warp02"/CASE/CAM
    manifest = base/"complete.json"
    require(manifest.resolve(strict=True)==manifest and
            sha(lateral_pairs.__file__)=="6ae8f545142ac535caae6899dc59deb73a59e84eaac6c0325aabb8fae331fbe6",
            "Unexpected warp or surface loader")
    data = read(manifest,WARP_SHA)
    require(data["verified"] is True and data["recam"] is False and data["case"]==CASE
            and data["camera"]==CAM and data["checkpoint"]==MODEL and data["fps"]==10
            and data["method"]==METHOD and data["route"]==ROUTE and data["canvas"]==list(CANVAS)
            and data["script_sha256"]==sha(HERE/"lateral_warp02/lateral_warp_source.py")
            and data["probe_sha256"]==sha(HERE/"lateral_warp01/lateral_warp.py")
            and data["renderer_sha256"]==sha(HERE/"lane_render01/lane_render.py")
            and data["frames"]==len(data["rows"])==199 and data["moved"]==75
            and [r["raw"] for r in data["rows"]]==list(range(199))
            and [r["raw"] for r in data["rows"] if not r["same_pose"]]==list(range(21,96)),
            "Unverified warp identity")
    pair = lateral_pairs.surface_pair(original,st,files)
    source_pair = read(original/str(st)/"pair.json",data["pairs_sha256"][str(st)])
    require(dict(pair,code=lateral_surface_queue.implementation())==source_pair
            and pair["surface_sha256"]==data["surface_sha256"] and
            pair["source_is_condition"] is False and pair["lateral_offset_m"]==0 and
            pair["frame_count"]==len(pair["rows"])==121,"Changed surface inputs")
    rows = []
    for j,r in enumerate(pair["rows"]):
        i = j+st
        item = data["rows"][i]
        source = item["source"]
        require(r["raw"]==i and item["source_timestamp_s"]==r["source_timestamp_s"]
                and item["pose_sha256"]==proof([r["source_T"],r["target_T"]])
                and item["same_pose"]==r["same_pose"] and item["fallback_changed"]==0
                and item["photo_sha256"]==r["source"]["sha256"]
                and item["condition_sha256"]==r["condition"]["sha256"]
                and item["input_sha256"]==r["input_sha256"]
                and set(source)==set(r["source"]) and (source["width"],source["height"])==CANVAS
                and source["rgb_sha256"]!=r["condition"]["rgb_sha256"],"Source binding")
        if r["same_pose"]:
            require(source==r["source"] and item["fallback_pixels"]==0,"Identity source changed")
        else:
            name = f"raw{i:03d}.png"
            file = base/name
            support = base/"mask"/name
            require(source["path"]==str(file) and file.resolve(strict=True)==file
                    and support.resolve(strict=True)==support and 0<item["photo_fraction"]<=1
                    and source["rgb_sha256"]!=r["source"]["rgb_sha256"],"Warp source or path")
            if files:
                rgb = png(file,source["sha256"])
                alpha = png(support,item["mask_sha256"],owner=True)
                condition = png(r["condition"]["path"],r["condition"]["sha256"])
                missing = alpha==0
                require(digest(rgb.tobytes())==source["rgb_sha256"] and ((alpha==255)|missing).all()
                        and int(missing.sum())==item["fallback_pixels"]
                        and np.array_equal(rgb[missing],condition[missing]),"Warp bytes or disocclusion")
        rows.append(dict(r,source=source))
    require(sha(manifest)==WARP_SHA,"Warp changed during verification")
    return dict(pair,rows=rows,method=METHOD,route=ROUTE,warp_sha256=WARP_SHA)


if __name__=="__main__":
    full = [warp_pair(st,True) for st in (0,78)]
    require(full==[warp_pair(st) for st in (0,78)],"Fast and full validation disagree")
    for a,b in zip(full[0]["rows"][78:],full[1]["rows"][:43]):
        require(a["raw"]==b["raw"] and a["source"]==b["source"] and
                a["condition"]["sha256"]==b["condition"]["sha256"],"Overlap binding")
    print(json.dumps(dict(warp_sha256=WARP_SHA,code_sha256=sha(__file__),pair_proofs=list(map(proof,full)),
                          verified=True,overlap=43,unique_frames=199,zero_offset_unchanged=124)))
