"""Read-only CPU attribution at raw145 and raw058, including the return to the logged pose.

From metric/progressive with the S1 interpreter, use
    CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 python -B -
and pass this file on stdin. Only a compact JSON receipt goes to stdout.
"""
import itertools
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tri_observation import (CAM, MODEL, NATIVE, Scene, digest, png, proof, read, require, sha)
from tri_audit import processed, verify_clock
from native_adapter import gpu, DATA, ROOT
import cpu_backend

CASES = ("right025", "right05", "left05")
LEFT = "front_left"
GOLD = gpu.S / "extension40/media/step_035000"
Y = np.arange(320)


def rounded(value):
    return np.round(np.asarray(value, float), 4).tolist()


def mae(a, b):
    return rounded(np.abs(a.astype(float)-b).mean())


def evidence(scene, raw):
    v = scene.photos[raw, LEFT]
    hashes = {k: sha(v[k]) for k in ("image", "instance", "depth")}
    require(all(hashes[k] == v["input_sha256"][k] for k in hashes), "Changed sensor input")
    image = png(v["image"], hashes["image"], size=NATIVE)
    labels = np.array(Image.open(v["instance"]))
    with np.load(v["depth"], allow_pickle=False) as data:
        depth = data["depth"]
    return image, labels, depth, dict(raw=raw, exposure_ms=v["exposure_offset_ms"],
                                      train=v["train"], sensor_sha256=hashes)


def inputs(scenes):
    """Recheck actual files against the original GPU strips, including both overlap copies."""
    reports, selected = {}, {}
    for case, scene in scenes.items():
        root = Path.cwd() / "gpu_runs" / (case + "_full01")
        done = read(root/"complete.json")
        require(done["verified"] and done["checkpoint"] == MODEL and done["case"] == case
                and done["binding"] == sha(root/"binding.json"), "Bad native binding")
        motion = [i for i, row in enumerate(scene.plan) if any(row["ego_delta_map_m"])]
        require(motion == list(range(21, 96)), "Unexpected lateral support")
        reports[case] = dict(active=[min(motion), max(motion)], return_raw=96, cameras={})
        for j, cam in enumerate(CAM):
            folder = root/"native"/case/cam
            h = done["receipts"][cam]
            manifest = read(folder/"complete.json", h)
            require(manifest["pins"] == done["binding"] and manifest["camera"] == cam and
                    len(manifest["rows"]) == 199, "Changed native receipt")
            pair_hashes, pairs = {}, {}
            for start in (0, 78):
                p, = (root/"tri"/cam).glob(f"boot_*/{start}/inputs/pair.json")
                pair_hashes[str(start)] = sha(p)
                pair = read(p)
                require(pair["checkpoint_sha256"] == MODEL and pair["camera"] == cam and
                        pair["root"] == str(root) and pair["method"] == "native" and
                        pair["raw_start"] == start and pair["case"] == case and
                        pair["raw_capture_sha"] == pair["input_sha"] == h and
                        len(pair["rows"]) == 121, "Incorrect source pair")
                for step, r in enumerate(pair["rows"]):
                    i = start+step
                    verify_clock(r, start, step, cam, manifest["rows"][i]["files"]["native.png"])
                    require(Path(r["source"]["path"]) == p.parent/"frames"/f"raw{i:03d}.png", "Source path")
                    pairs.setdefault(i, []).append(r["source"])
            checked, keys = 0, []
            for i, row in enumerate(manifest["rows"]):
                scene.calibration(i, cam, row)
                require(row["gold_error"] == 0 and (row["changed"] > 0) == (i in motion),
                        "Native difference outside lateral support")
                if i < 96 and i != 58:
                    continue
                d = folder/f"raw{i:03d}"
                require(row == read(d/"receipt.json"), "Original record mismatch")
                data = {k: png(d/(k+".png"), row["files"][k+".png"], "owner" in k, size=NATIVE)
                        for k in ("native", "base", "owner", "base_owner")}
                require(digest(data["native"].tobytes()) == row["rgb"] and
                        digest(data["base"].tobytes()) == row["base"], "RGBA evidence changed")
                if i >= 96:
                    require(np.array_equal(data["native"], data["base"]) and
                            np.array_equal(data["owner"], data["base_owner"]), "Failed to restore")
                if case == CASES[0]:
                    with Image.open(GOLD/f"raw{i:03d}.png") as gold:
                        strip = np.array(gold.convert("RGB"))[:, 480*j:480*(j+1)]
                    require(np.array_equal(data["base"], strip), "35K original strip changed")
                target = processed(data["native"])
                for src in pairs[i]:
                    x = png(src["path"], src["sha256"])
                    require(digest(x.tobytes()) == src["rgb_sha256"] and np.array_equal(x, target),
                            "Wrong preprocessed inputs")
                    checked += int(i >= 96)
                if i >= 96:
                    keys.append([i, row["rgb"], row["files"]["owner.png"], digest(target.tobytes())])
                if cam == LEFT and i in (58, 145):
                    selected[case, i] = data
            require(checked == 128 and len(keys) == 103, "Missing overlap entries")
            reports[case]["cameras"][cam] = dict(manifest_sha256=h, pair_sha256=pair_hashes,
                restored_rgb_and_owner=len(keys), restored_window_inputs=checked,
                restored_rgb_owner_input_sha256=proof(keys))
    for cam in CAM:
        require(len({r["cameras"][cam]["restored_rgb_owner_input_sha256"] for r in reports.values()}) == 1,
                "Different post-return inputs")
    for raw in (58, 145):
        require(all(np.array_equal(selected[case, raw]["base"], selected[CASES[0], raw]["base"])
                    for case in CASES), "Inconsistent reference")
    return reports, selected


def render_static(be, scene, raw, case):
    K, pose = gpu.calibration(scene.photos[raw, LEFT])
    require(np.max(np.abs(K-be.K)) < 1e-4, "Intrinsics do not match frozen static scene")
    if case != "log":
        pose[:3, 3] += scene.plans[case][raw]["ego_delta_map_m"]
    return be.render(pose @ np.linalg.inv(be.T), {}, be.tags)


def appearance(rgb, region):
    a = rgb[region].astype(float)
    r, g, b = a.T
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    grad = np.hypot(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))/8
    return dict(mean_rgb=rounded(a.mean(0)), red_le_3_pct=rounded(100*np.mean(r <= 3)),
                excess_cyan_pct=rounded(100*np.mean((g-r > 40) & (b-r > 40))),
                channel_range=rounded(np.ptp(a, axis=1).mean()), gradient=rounded(grad[region].mean()))


def actors(scene, be, selected):
    actual, labels, _, receipt = evidence(scene, 145)
    data = selected[CASES[0], 145]
    rgb, owner = data["base"], data["base_owner"]
    static = render_static(be, scene, 145, "log")["rgb"]
    tracks = read(ROOT/"candidates.json")["aliases"]
    registry = read(ROOT/"registry.json")["aliases"]
    source = read(DATA/"actor_mapping.json")
    K, pose = gpu.calibration(scene.photos[145, LEFT])
    pose[:3, 3] -= gpu.OFFSET
    out = {}
    for name in ("a10", "a1"):
        tid = tracks[name]
        tag = scene.owner_ids[name]
        require(tag in be.tags and registry[name]["renderable"] and
                source["track_to_owner"][tid] == registry[name]["tag"] == tag
                and source["owner_to_track"][str(tag)] == tid, "Actor identity")
        box, = [b for b in scene.frames[145]["boxes"] if b["track_id"] == tid]
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        xyz = np.asarray(list(itertools.product([-.5, .5], repeat=3))) * box["dimensions"]
        xyz = xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + box["xyz"]
        q = (xyz-pose[:3, 3]) @ pose[:3, :3] @ K.T
        uv = q[:, :2] / q[:, 2:]
        mask = owner == tag
        y, x = np.nonzero(mask)
        require(len(x) > 1000 and np.mean(labels[mask] == tag) > .9, "Insufficient identity overlap")
        images = {"actual":actual, "native35k":rgb, "static_only":static}
        images.update({case:selected[case,145]["native"] for case in CASES})
        out[name] = dict(track_id=tid, render_tag=tag, independent=True,
            dimensions_m=rounded(box["dimensions"]), box_native_xyxy=rounded([*uv.min(0), *uv.max(0)]),
            owner_xyxy=[int(x.min()), int(y.min()), int(x.max()), int(y.max())], owner_n=len(x),
            owner_in_instance_pct=rounded(100*np.mean(labels[mask] == tag)),
            mean_abs_rgb_error_vs_actual=rounded(np.abs(rgb[mask].astype(float)-actual[mask]).mean(0)),
            static_vs_native_mae=mae(static[mask], rgb[mask]),
            appearance={k:appearance(img, mask) for k,img in images.items()})
    return dict(**receipt, camera=LEFT, actors=out, native_rgb_sha256=digest(rgb.tobytes()),
                static_only_rgb_sha256=digest(static.tobytes()),
                static_only_other_pixels_mae=mae(static[owner == 0], rgb[owner == 0]),
                convention="Visible 35K argmax owner. Cuboids at frame time without exposure interpolation. "
                           "Static-only removes all independent actors and their explicit shadows. "
                           "Excess cyan means G-R > 40 and B-R > 40. Gradient is Sobel magnitude / 8.")


def line(rgb, center):
    # Segment the continuous bright shaft in a narrow strip. The red channel
    # separates the achromatic white paint from the blue sky and dark trees.
    idx = np.rint(center).astype(int)[:, None] + np.arange(-15, 16)
    red = rgb[Y[:,None], idx, 0].astype(float)
    weights = np.clip((red-130)/30, 0, 1)
    width = weights.sum(1)
    return (weights*idx).sum(1)/width.clip(.001), width


def pole(scene, be, selected):
    actual, _, depth, receipt = evidence(scene, 58)
    K, pose = gpu.calibration(scene.photos[58, LEFT])
    ys, xs = np.indices(depth.shape)
    near = (ys >= 130) & (ys < 230) & (xs >= 75) & (xs < 120) & (depth > 4) & (depth < 8)
    require(near.sum() > 200, "Missing lidar evidence")
    z = float(np.median(depth[near]))
    actual_x, actual_width = line(actual, 99-.024*Y)
    base = selected[CASES[0],58]
    base_x, base_width = line(base["base"], actual_x)
    names = ("log",) + CASES
    static = {name:render_static(be, scene, 58, name) for name in names}
    # Re-render only 4-8 m static Gaussian centres. This mask is fixed in
    # original optical z for every pose. Restore the in-memory opacities.
    transform = np.linalg.inv(pose) @ be.frame.origin
    z0 = be.frame.raw[:,:3] @ transform[2,:3].astype("f") + transform[2,3]
    opacity = be.frame.raw[:,3].copy()
    try:
        be.frame.raw[(z0 < 4) | (z0 > 8),3] = 0
        isolate = {name:render_static(be, scene, 58, name) for name in names}
    finally:
        be.frame.raw[:,3] = opacity
    bands = ((8,48),(75,115),(140,180),(207,247),(260,298))
    results = {}
    for name in names:
        if name == "log":
            rgb, owner = base["base"], base["base_owner"]
            shift = np.zeros(3)
        else:
            rgb, owner = [selected[name,58][k] for k in ("native","owner")]
            shift = np.array(scene.plans[name][58]["ego_delta_map_m"]) @ pose[:3,:3]
        dx = ((base_x-K[0,2])*shift[2]-K[0,0]*shift[0]) / (z-shift[2])
        center, width = line(rgb, base_x+dx)
        require(np.min(width[8:298]) > 2, "Lost reference shaft")
        axis = np.rint(center).astype(int)
        region = np.abs(xs-center[:,None]) < 15
        require((owner[region] == 0).all(), "Unexpected actor on pole")
        idx = (Y[:,None],axis[:,None]+np.arange(-2,3))
        alpha = isolate[name]["alpha"][idx]
        weight = isolate[name]["alpha"] * (np.abs(xs-center[:,None]) <= 20)
        alpha_x = (weight*xs).sum(1) / weight.sum(1).clip(.001)
        near_z = isolate[name]["depth"][idx]
        full_z = static[name]["depth"][idx]
        def band(lo, hi):
            med = lambda a: rounded(np.median(a[lo:hi]))
            return dict(y=[lo,hi-1], visible_x=med(center), actual_x=med(actual_x),
                width_px=med(width), actual_width_px=med(actual_width), native_width_px=med(base_width),
                observed_dx=med(center-base_x), predicted_dx=med(dx), near_alpha=med(alpha),
                near_z_m=med(near_z), all_static_z_m=med(full_z), near_center_minus_visible_px=med(alpha_x-center))
        results[name] = dict(camera_shift_m=rounded(shift), static_only_vs_gpu_in_strip_mae=mae(
            static[name]["rgb"][region],rgb[region]), static_owner_n=int(region.sum()),
            bands=[band(*b) for b in bands])
    return dict(**receipt, camera=LEFT, lidar_points=int(near.sum()), lidar_p10_p50_p90_m=rounded(
        np.percentile(depth[near], [10,50,90])), profiles=results,
        convention="Native 480x320 coordinates. Shaft x and width use red response clipped from 130 to 160. "
        "Depth medians over centre +/-2 px. Near static Gaussian centres at 4-8 m original camera z. "
        "All-static z is opacity-normalized weighted depth, not first intersection. LiDAR optical z in "
        "[75,119] x [130,229] filtered to 4-8 m. Predicted dx uses its median and original 35K shaft x. "
        "Actual RGB only exists for the original pose. No displaced-view RGB ground truth.")


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    cv2.setNumThreads(1)
    scenes = {name:Scene(name) for name in CASES}
    sc = scenes[CASES[0]]
    reports, data = inputs(scenes)
    anchor = read(cpu_backend.ANCHOR/"audit.json")
    names = ("raw070_0.npz","aux070_0.npz")
    anchor_files = {f:gpu._sha(cpu_backend.ANCHOR/f) for f in names}
    require(all(v == anchor["files"][k] for k,v in anchor_files.items()), "Static cache changed")
    be = cpu_backend.Backend(0)
    require(be.frame.threads == 1 and np.max(np.abs(be.T-gpu.calibration(
        sc.photos[70,LEFT])[1])) < 1e-5, "Reference pose mismatch")
    return dict(verified=True, scope="Native and prepared ReCam inputs only", checkpoint=MODEL,
        implementation_sha256=os.environ.get("LATERAL_SCRIPT_SHA"), catalog_sha256=sc.scene["catalog_sha256"],
        anchor_sha256=anchor_files, static_renderer_sha256=sha(ROOT/"libsplat_metric.so"),
        cases=reports, restored_raw=[96,198], raw145=actors(sc,be,data), raw058=pole(sc,be,data),
        training_updates=0, gpu_queries=0)


if __name__ == "__main__":
    print(json.dumps(main(),allow_nan=False,separators=(",",":")))
