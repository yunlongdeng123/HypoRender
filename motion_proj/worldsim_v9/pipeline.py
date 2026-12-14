"""57帧 probe 的原有算子封装；root 显式指定仓库外输出目录。

build / guard / repair / luma 沿用已交付实现。只改变路径注入和相对导入，
不改变掩码、供体、几何门限、颜色合成或亮度预算。
"""
from __future__ import annotations
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
from PIL import Image

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)

def rgb(path, mode="RGB"):
    with Image.open(path) as image:
        assert image.size == (480, 320), (path, image.size)
        return np.asarray(image.convert(mode)).copy()

def png(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if value.dtype != np.uint8:
        value = np.rint(value).clip(0, 255).astype(np.uint8)
    Image.fromarray(value).save(path, compress_level=4)

def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()

def build(manifest, root):
    OUT = Path(root)
    from .local_edit import LocalEditConfig, regions, local_static, temporal_adjustment, compose_static_delta
    from scipy.ndimage import binary_dilation

    started = time.monotonic()
    poses = dict(np.load(OUT / "inputs/poses.npz"))
    with np.load(OUT / "inputs/vehicle_regions.npz") as data:
        vehicle_regions = np.unpackbits(data["regions_packed"], axis=2).astype(bool)
        targets = np.unpackbits(data["targets_packed"], axis=2).astype(bool)
    plane = np.asarray(read_json(OUT / "inputs/ground.json")["ground_proxy"]["plane_world"])
    yy, xx = np.indices((320, 480))
    pix = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    frames = {}
    configs = {name: LocalEditConfig(core_margin_px=margin) for name, margin in [("local8", 8), ("local16", 16)]}
    write_json(OUT / "protocol_source_audit_addendum.json", {
        "registered_unix_seconds": time.time(), "stage": "source-only inspection before candidate metrics",
        "finding": "Source static ghosts and purple streaks extend well outside A9/A20 silhouettes and observed vehicle regions, notably raw000/raw005/raw012.",
        "change": "Protect all previously approved strong road repairs (max channel change >=24 levels, dilated 3px) and existing vehicle-region masks in addition to native/edited vehicle supports. Preserve this full core exactly in every candidate.",
        "new_observed_RGB_used": False, "configurations": {k: v.document() for k, v in configs.items()},
        "temporal_core_policy": "Keep the entire repair core unchanged; first probe only regularizes its exterior transition. Vehicle shape consistency is measured, not modified.",
    })
    for raw in manifest["frame_ids"]:
        folder = OUT / f"inputs/frames/{raw:03d}"
        geom = dict(np.load(folder / "geometry.npz"))
        native, edited = rgb(folder / "native_static.png"), rgb(folder / "static.png")
        car = rgb(folder / "a20.png", "RGBA")
        old = rgb(folder / "native_a20_rgba.png", "RGBA")
        support = (rgb(folder / "native_a9_alpha.png", "L") > 0) | (old[..., 3] > 0) | (car[..., 3] > 0) | targets[raw]
        actor_guard = binary_dilation(support, iterations=2)
        all_vehicles_guard = binary_dilation(support | vehicle_regions[raw], iterations=3)
        rays = pix @ np.linalg.inv(poses["K_raster"][raw]).T
        transform = np.linalg.inv(poses["T_camera_from_world"][raw])
        world = (rays * geom["static_depth_m"][..., None]) @ transform[:3, :3].T + transform[:3, 3]
        on_road = np.abs(world @ plane[:3] + plane[3]) <= .3
        eligible = ((yy >= 176) & (geom["static_depth_m"] > .5) & (geom["static_depth_m"] < 100) &
                    (geom["static_alpha"] > .8) & (geom["keep_static_weight"] > .8) &
                    (geom["remove_a9_static_weight"] > .8) & on_road & ~all_vehicles_guard)
        frames[raw] = {"raw": raw, "native": native, "edited": edited, "geometry": geom, "support": support,
                       "actor_guard": actor_guard, "eligible": eligible, "car": car, "regions_by_variant": {}}
        for variant, config in configs.items():
            reg = regions(native, edited, actor_guard, vehicle_regions[raw], config)
            frames[raw]["regions_by_variant"][variant] = reg
        reg = frames[raw]["regions_by_variant"]["local8"]
        frames[raw]["regions"] = reg
        frames[raw]["local"] = edited.copy() if raw == 119 else local_static(native, edited, reg["weight"])
        frames[raw]["delta"] = frames[raw]["local"].astype(np.float32) - native
    all_audits = {}
    for raw, frame in frames.items():
        folder = OUT / f"inputs/frames/{raw:03d}"
        audit = {}
        for variant in ["local8", "local16", "temporal"]:
            reg = frame["regions_by_variant"]["local8" if variant == "temporal" else variant]
            candidate = frame["edited"].copy() if raw == 119 else local_static(frame["native"], frame["edited"], reg["weight"])
            temporal = {"changed_pixels": 0}
            if variant == "temporal":
                donors = [frames[r] for r in (raw - 2, raw - 1, raw + 1, raw + 2) if r in frames and
                          all(mid in frames for mid in range(min(raw, r), max(raw, r) + 1))]
                adjustment, temporal = temporal_adjustment(frame, donors, poses, configs["local8"])
                candidate = np.rint(candidate.astype(np.float32) + adjustment).clip(0, 255).astype("u1")
            keep = reg["keep"] if raw != 119 else np.zeros((320, 480), bool)
            assert np.array_equal(candidate[keep], frame["native"][keep])
            assert np.array_equal(candidate[reg["core"]], frame["edited"][reg["core"]])
            assert np.array_equal(candidate[frame["actor_guard"]], frame["edited"][frame["actor_guard"]])
            if raw == 119:
                assert np.array_equal(candidate, frame["edited"])
            dest = OUT / f"variants/{variant}/{raw:03d}"
            png(dest / "static.png", candidate)
            png(dest / "mask.png", reg["weight"] * 255)
            png(dest / "core.png", reg["core"].astype("u1") * 255)
            png(dest / "temporal_change.png", np.max(np.abs(candidate.astype(float) - frame["local"]), axis=-1) * 32 if variant == "temporal" else np.zeros((320, 480), "u1"))
            for name in ("joint", "delete_a9"):
                weight = frame["geometry"]["keep_static_weight" if name == "joint" else "remove_a9_static_weight"]
                before = rgb(folder / (name + ".png"))
                after = compose_static_delta(before, frame["edited"], candidate, weight,
                                             frame["geometry"]["static_alpha"], frame["actor_guard"])
                png(dest / (name + ".png"), after)
            shutil.copyfile(folder / "a20.png", dest / "a20.png")
            png(dest / "a20_alpha.png", frame["car"][..., 3])
            changed = candidate.astype(np.int16) - frame["edited"]
            audit[variant] = {
                "keep_pixels": int(keep.sum()), "core_pixels": int(reg["core"].sum()),
                "transition_pixels": int(reg["transition"].sum()), "support_pixels": int((reg["weight"] > 0).sum()),
                "changed_pixels": int(np.any(changed != 0, axis=-1).sum()),
                "keep_max_error_levels": int(np.abs(candidate.astype(np.int16) - frame["native"])[keep].max(initial=0)),
                "core_max_error_levels": int(np.abs(changed[reg["core"]]).max(initial=0)),
                "vehicle_guard_max_error_levels": int(np.abs(changed[frame["actor_guard"]]).max(initial=0)),
                "a20_rgba_sha256": digest(dest / "a20.png"), "anchor_locked": raw == 119,
                "temporal": temporal,
            }
            assert audit[variant]["a20_rgba_sha256"] == digest(folder / "a20.png")
        all_audits[str(raw)] = audit
        print("BUILT", raw, [audit[k]["changed_pixels"] for k in audit], flush=True)
    write_json(OUT / "evidence/frame_audits.json", all_audits)
    write_json(OUT / "evidence/compute.json", {"cpu_build_wall_seconds": time.monotonic() - started,
               "diffusion_calls": 0, "denoising_steps": 0, "scene_training_updates": 0, "cuda_used": False,
               "frame_count": len(frames), "variants": 3})

def guard(manifest, root):
    OUT = Path(root)
    from .local_edit import source_priority
    audits = read_json(OUT / "evidence/frame_audits.json")
    started = time.monotonic()
    protected = {}
    for raw in manifest["frame_ids"]:
        tag = f"{raw:03d}"
        priority = source_priority(raw, manifest["frames"][str(raw)])
        source = OUT / f"inputs/frames/{tag}" if priority else OUT / f"variants/temporal/{tag}"
        dest = OUT / f"variants/guarded/{tag}"
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("static.png", "joint.png", "delete_a9.png", "a20.png"):
            shutil.copyfile(source / name, dest / name)
        car = rgb(dest / "a20.png", "RGBA")
        png(dest / "a20_alpha.png", car[..., 3])
        if priority:
            png(dest / "mask.png", np.full((320, 480), 255, "u1"))
            png(dest / "core.png", np.full((320, 480), 255, "u1"))
            png(dest / "temporal_change.png", np.zeros((320, 480), "u1"))
            protected[str(raw)] = priority
            audit = dict(audits[str(raw)]["temporal"], keep_pixels=0, core_pixels=480*320,
                         transition_pixels=0, support_pixels=480*320, changed_pixels=0,
                         temporal={"changed_pixels": 0}, priority_guard=priority)
        else:
            for name in ("mask.png", "core.png", "temporal_change.png"):
                shutil.copyfile(source / name, dest / name)
            audit = dict(audits[str(raw)]["temporal"], priority_guard=None)
        audits[str(raw)]["guarded"] = audit
    write_json(OUT / "evidence/frame_audits.json", audits)
    write_json(OUT / "protocol_source_priority_addendum.json", {
        "registered_unix_seconds": time.time(),
        "basis": "Calibration raw004-008 road RGB MAE regressed about one level when observation-backed selections were replaced with native pixels. Source provenance reveals these exact five frames already contain observed-road preservation.",
        "rule": "Approved raw119 and all existing observation-backed selections bypass the rollback and consensus. Other frames use the unchanged predefined temporal candidate. No candidate uses new observed RGB or per-frame evaluation errors for gating.",
        "protected": protected, "new_variant": "guarded", "parent": "temporal",
        "cpu_guard_wall_seconds": time.monotonic()-started,
    })
    print("SOURCE PRIORITY PROTECTED", protected, flush=True)

def repair(manifest, root):
    OUT = Path(root)
    from .local_edit import (LocalEditConfig, regions, protect_chroma_halo, local_static,
                            source_priority, temporal_adjustment, compose_static_delta)
    from scipy.ndimage import binary_dilation
    config = LocalEditConfig()
    started = time.monotonic()
    write_json(OUT / "protocol_chroma_halo_addendum.json", {
        "registered_unix_seconds": time.time(),
        "finding": "Full-frame contact-sheet review found weak broad magenta stains reintroduced by the local/native rollback, especially raw000-003 and raw010-024, despite lower aggregate errors.",
        "source_only_rule": "Road-height source magenta chroma (R+B)/2-G >=3 levels, chroma reduction by the existing selected edit >=2 levels, and max RGB edit >=4 levels. Dilate this cue 4px into the protected repair core and use a 12px outer transition. Preserve source-priority bypasses.",
        "new_variant": "repair", "new_observed_rgb_used": False,
        "temporal": "Same frozen-neighbor consensus and confidence gates, recomputed on the extended core; no recursive propagation.",
    })
    poses = dict(np.load(OUT / "inputs/poses.npz"))
    with np.load(OUT / "inputs/vehicle_regions.npz") as data:
        vehicle_regions = np.unpackbits(data["regions_packed"], axis=2).astype(bool)
        targets = np.unpackbits(data["targets_packed"], axis=2).astype(bool)
    plane = np.asarray(read_json(OUT / "inputs/ground.json")["ground_proxy"]["plane_world"])
    yy, xx = np.indices((320,480)); pix = np.stack((xx,yy,np.ones_like(xx)),-1)
    frames = {}
    for raw in manifest["frame_ids"]:
        folder = OUT / f"inputs/frames/{raw:03d}"
        native, edited = rgb(folder/"native_static.png"), rgb(folder/"static.png")
        car, old = rgb(folder/"a20.png","RGBA"), rgb(folder/"native_a20_rgba.png","RGBA")
        support = (rgb(folder/"native_a9_alpha.png","L")>0)|(old[...,3]>0)|(car[...,3]>0)|targets[raw]
        actor_guard = binary_dilation(support,iterations=2)
        reg = protect_chroma_halo(native,edited,regions(native,edited,actor_guard,vehicle_regions[raw],config),config)
        priority = source_priority(raw,manifest["frames"][str(raw)])
        local = edited.copy() if priority else local_static(native,edited,reg["weight"])
        geom = dict(np.load(folder/"geometry.npz"))
        rays = pix @ np.linalg.inv(poses["K_raster"][raw]).T
        transform = np.linalg.inv(poses["T_camera_from_world"][raw])
        world = (rays*geom["static_depth_m"][...,None])@transform[:3,:3].T+transform[:3,3]
        on_road = np.abs(world@plane[:3]+plane[3])<=.3
        eligible=((yy>=176)&(geom["static_depth_m"]>.5)&(geom["static_depth_m"]<100)&
                  (geom["static_alpha"]>.8)&(geom["keep_static_weight"]>.8)&(geom["remove_a9_static_weight"]>.8)&
                  on_road&~binary_dilation(support|vehicle_regions[raw],iterations=3))
        frames[raw] = {"raw":raw,"native":native,"edited":edited,"local":local,"delta":local.astype("f4")-native,
                       "geometry":geom,"regions":reg,"eligible":eligible,"actor_guard":actor_guard,
                       "priority":priority,"car":car}
    audits=read_json(OUT/"evidence/frame_audits.json")
    for raw, frame in frames.items():
        folder=OUT/f"inputs/frames/{raw:03d}"; dest=OUT/f"variants/repair/{raw:03d}"
        reg=frame["regions"]; adjustment=np.zeros_like(frame["delta"]); temporal={"changed_pixels":0}
        if not frame["priority"]:
            donors=[frames[r] for r in (raw-2,raw-1,raw+1,raw+2) if r in frames and
                    all(mid in frames for mid in range(min(raw,r),max(raw,r)+1))]
            adjustment,temporal=temporal_adjustment(frame,donors,poses,config)
        candidate=np.rint(frame["local"].astype("f4")+adjustment).clip(0,255).astype("u1")
        keep=reg["keep"] if not frame["priority"] else np.zeros((320,480),bool)
        core=reg["core"] if not frame["priority"] else np.ones((320,480),bool)
        assert np.array_equal(candidate[keep],frame["native"][keep])
        assert np.array_equal(candidate[core],frame["edited"][core])
        png(dest/"static.png",candidate)
        png(dest/"mask.png",reg["weight"]*255 if not frame["priority"] else np.full((320,480),255,"u1"))
        png(dest/"core.png",core.astype("u1")*255)
        png(dest/"temporal_change.png",np.max(np.abs(adjustment),-1)*32)
        for field,weight_key in [("joint","keep_static_weight"),("delete_a9","remove_a9_static_weight")]:
            before=rgb(folder/(field+".png"))
            after=compose_static_delta(before,frame["edited"],candidate,frame["geometry"][weight_key],
                                       frame["geometry"]["static_alpha"],frame["actor_guard"])
            png(dest/(field+".png"),after)
        shutil.copyfile(folder/"a20.png",dest/"a20.png")
        png(dest/"a20_alpha.png",frame["car"][...,3])
        png(dest/"difference.png",np.abs(candidate.astype("i2")-frame["edited"])*8)
        changed=candidate.astype("i2")-frame["edited"]
        audits[str(raw)]["repair"]={"keep_pixels":int(keep.sum()),"core_pixels":int(core.sum()),
             "transition_pixels":int(reg["transition"].sum()) if not frame["priority"] else 0,
             "chroma_halo_pixels":int(reg["chroma_halo"].sum()),
             "changed_pixels":int(np.any(changed!=0,axis=-1).sum()),
             "keep_max_error_levels":int(np.abs(candidate.astype("i2")-frame["native"])[keep].max(initial=0)),
             "core_max_error_levels":int(np.abs(changed[core]).max(initial=0)),
             "vehicle_guard_max_error_levels":int(np.abs(changed[frame["actor_guard"]]).max(initial=0)),
             "a20_rgba_sha256":digest(dest/"a20.png"),"priority_guard":frame["priority"],"temporal":temporal}
        print("REPAIR HALO",raw,int(reg["chroma_halo"].sum()),flush=True)
    write_json(OUT/"evidence/frame_audits.json",audits)
    write_json(OUT/"evidence/repair_compute.json",{"cpu_wall_seconds":time.monotonic()-started,"diffusion_calls":0,"scene_updates":0})

def luma(manifest, root):
    OUT = Path(root)
    from .local_edit import luminance_consensus, source_priority, compose_static_delta
    from scipy.ndimage import binary_dilation, gaussian_filter
    poses=dict(np.load(OUT/"inputs/poses.npz")); frames={}
    with np.load(OUT/"inputs/vehicle_regions.npz") as data:
        regions=np.unpackbits(data["regions_packed"],axis=2).astype(bool)
    plane=np.asarray(read_json(OUT/"inputs/ground.json")["ground_proxy"]["plane_world"])
    yy,xx=np.indices((320,480));pix=np.stack((xx,yy,np.ones_like(xx)),-1)
    write_json(OUT/"protocol_luminance_addendum.json",{
        "registered_unix_seconds":time.time(),"new_variant":"luma","parent":"repair",
        "finding":"Keeping the broad weak-color repair fixes the visual regression but leaves almost all visible-road flicker. Geometry and chroma preservation can be separated from bounded luminance consistency.",
        "rule":"Use frozen +/-1,2-frame, depth/visibility/texture-gated donors. Robust low-frequency edit-luminance consensus needs >=2 donors and <=8-level range. Apply an equal integer RGB offset of at most 3 levels, feathered over 3px. Exclude high-contrast edges (luminance gradient >8, dilated 2px), all vehicle support, unsafe gamut, and source-priority frames.",
        "sigma_px":2,"new_observed_rgb_used":False,"core_chroma_and_geometry_locked":True,
        "core_pixel_luminance_budget_levels":3,"core_RGB_pixel_exact":False})
    for raw in manifest["frame_ids"]:
        folder=OUT/f"inputs/frames/{raw:03d}";parent=OUT/f"variants/repair/{raw:03d}"
        native,edited=rgb(folder/"native_static.png"),rgb(parent/"static.png")
        geom=dict(np.load(folder/"geometry.npz")); car=rgb(folder/"a20.png","RGBA")
        support=(rgb(folder/"native_a9_alpha.png","L")>0)|(rgb(folder/"native_a20_rgba.png","RGBA")[...,3]>0)|(car[...,3]>0)
        guard=binary_dilation(support,iterations=2)
        rays=pix@np.linalg.inv(poses["K_raster"][raw]).T;t=np.linalg.inv(poses["T_camera_from_world"][raw])
        world=(rays*geom["static_depth_m"][...,None])@t[:3,:3].T+t[:3,3]
        weight=rgb(parent/"mask.png","L")/255
        eligible=((yy>=176)&(geom["static_depth_m"]>.5)&(geom["static_depth_m"]<100)&
                  (geom["static_alpha"]>.8)&(geom["keep_static_weight"]>.8)&(geom["remove_a9_static_weight"]>.8)&
                  (np.abs(world@plane[:3]+plane[3])<=.3)&~binary_dilation(support|regions[raw],iterations=3)&(weight>.99))
        luminance=edited@np.array([.2126,.7152,.0722],dtype="f4")
        edges=np.zeros((320,480),bool)
        for axis in (0,1):
            gradient=np.abs(np.diff(luminance,axis=axis))>8
            if axis==0:edges[:-1]|=gradient;edges[1:]|=gradient
            else:edges[:,:-1]|=gradient;edges[:,1:]|=gradient
        eligible&=~binary_dilation(edges,iterations=2)&(edited.min(-1)>=3)&(edited.max(-1)<=252)
        delta=(edited.astype("f4")-native)@np.array([.2126,.7152,.0722],dtype="f4")
        coverage=gaussian_filter(eligible.astype("f4"),2)
        filtered=np.divide(gaussian_filter(delta*eligible,2),coverage,out=np.zeros_like(delta),where=coverage>0)
        eligible&=coverage>.95
        frames[raw]={"raw":raw,"native":native,"edited":edited,"geometry":geom,"actor_guard":guard,
                     "luma_delta":filtered,"luma_eligible":eligible,"edges":edges,
                     "priority":source_priority(raw,manifest["frames"][str(raw)])}
    audits=read_json(OUT/"evidence/frame_audits.json")
    for raw,frame in frames.items():
        parent=OUT/f"variants/repair/{raw:03d}";folder=OUT/f"inputs/frames/{raw:03d}";dest=OUT/f"variants/luma/{raw:03d}"
        donors=[frames[r] for r in (raw-2,raw-1,raw+1,raw+2) if r in frames and
                all(mid in frames for mid in range(min(raw,r),max(raw,r)+1))]
        offset,meta=luminance_consensus(frame,donors,poses)
        after=(frame["edited"].astype("i2")+offset[...,None]).astype("u1")
        change=after.astype("i2")-frame["edited"]
        assert np.array_equal(change[...,0],change[...,1]) and np.array_equal(change[...,1],change[...,2])
        assert not np.any(change[frame["actor_guard"]]) and not np.any(change[frame["edges"]])
        png(dest/"static.png",after)
        for field,key in [("joint","keep_static_weight"),("delete_a9","remove_a9_static_weight")]:
            png(dest/(field+".png"),compose_static_delta(rgb(parent/(field+".png")),frame["edited"],after,
                frame["geometry"][key],frame["geometry"]["static_alpha"],frame["actor_guard"]))
        for name in ("mask.png","core.png","a20.png","a20_alpha.png"):
            shutil.copyfile(parent/name,dest/name)
        png(dest/"temporal_change.png",np.abs(offset)*64)
        png(dest/"difference.png",np.abs(after.astype("i2")-rgb(folder/"static.png"))*8)
        old=audits[str(raw)]["repair"]
        audits[str(raw)]["luma"]={**old,"core_max_error_levels":int(np.abs(change).max(initial=0)),
            "core_chroma_max_error_levels":0,"core_geometry_changed":False,"luminance":meta,
            "temporal":meta,"changed_pixels":int(np.any(after!=rgb(folder/"static.png"),axis=-1).sum()),
            "a20_rgba_sha256":digest(dest/"a20.png")}
        print("LUMA",raw,meta["changed_pixels"],flush=True)
    write_json(OUT/"evidence/frame_audits.json",audits)
