"""对仓库外的冻结 S1 输入运行 CPU 局部回接与时序 probe。"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .pipeline import build, guard, luma, read_json, repair, write_json

SHAPE = (320, 480)
COMMON = ("poses.npz", "vehicle_regions.npz", "ground.json")
IMAGES = (
    "native_static.png", "static.png", "native_joint.png", "joint.png",
    "native_delete_a9.png", "delete_a9.png", "native_a9_alpha.png",
    "native_a20_rgba.png", "a20.png",
)
GEOMETRY = ("static_depth_m", "static_alpha", "keep_static_weight", "remove_a9_static_weight")


def validate_inputs(source: Path, evaluate: bool = False):
    """先核对几何与来源字段；缺失来源不能默认为纯生成结果。"""
    source = Path(source).resolve()
    manifest = read_json(source / "manifest.json")
    ids = manifest.get("frame_ids")
    if (not isinstance(ids, list) or not ids or
            any(type(raw) is not int or not 0 <= raw < 199 for raw in ids) or
            ids != sorted(set(ids))):
        raise ValueError("frame_ids 必须是升序、不重复的 S1 原始帧号（0–198）")
    for name in COMMON:
        if not (source / name).is_file():
            raise ValueError(f"缺少公共输入：{name}")
    with np.load(source / "poses.npz", allow_pickle=False) as poses:
        for name, tail in (("K_raster", (3, 3)), ("T_camera_from_world", (4, 4))):
            array = poses[name]
            if array.shape[1:] != tail or len(array) <= max(ids) or not np.isfinite(array[ids]).all():
                raise ValueError(f"无效相机数组：{name}")
            if np.any(np.abs(np.linalg.det(array[ids])) < 1e-10):
                raise ValueError(f"相机矩阵不可逆：{name}")
    with np.load(source / "vehicle_regions.npz", allow_pickle=False) as regions:
        for name in ("regions_packed", "targets_packed"):
            array = regions[name]
            if array.dtype != np.uint8 or array.shape[1:] != (320, 60) or len(array) <= max(ids):
                raise ValueError(f"无效车辆区域：{name}")
    plane = np.asarray(read_json(source / "ground.json")["ground_proxy"]["plane_world"])
    if plane.shape != (4,) or not np.isfinite(plane).all() or not np.isclose(np.linalg.norm(plane[:3]), 1):
        raise ValueError("道路平面必须有四个有限系数，法向须归一化")
    if evaluate:
        with np.load(source / "observation_masks.npz", allow_pickle=False) as masks:
            array = masks["clear_packed"]
            if array.dtype != np.uint8 or array.shape[1:] != (320, 60) or len(array) <= max(ids):
                raise ValueError("无效实拍评价掩码")
    for raw in ids:
        provenance = manifest.get("frames", {}).get(str(raw), {})
        if type(provenance.get("baseline_contains_observed_rgb")) is not bool:
            raise ValueError(f"raw{raw:03d} 缺少 baseline_contains_observed_rgb 布尔来源标记")
        folder = source / f"frames/{raw:03d}"
        for name in IMAGES + (("observed.png",) if evaluate else ()):
            with Image.open(folder / name) as image:
                if image.size != (480, 320):
                    raise ValueError(f"{folder / name} 应为 480×320")
                if name in ("native_a20_rgba.png", "a20.png") and image.mode != "RGBA":
                    raise ValueError(f"{folder / name} 应为 RGBA")
        with np.load(folder / "geometry.npz", allow_pickle=False) as geometry:
            for name in GEOMETRY:
                array = geometry[name]
                if array.shape != SHAPE or not np.isfinite(array).all() or np.any(array < 0):
                    raise ValueError(f"raw{raw:03d} 无效几何数组：{name}")
            alpha = geometry["static_alpha"]
            if np.any(alpha > 1.0001):
                raise ValueError("独立层 alpha 超出 [0,1]")
            for name in GEOMETRY[2:]:
                if np.any(geometry[name] > alpha + 1e-4) or np.any((alpha == 0) & (geometry[name] != 0)):
                    raise ValueError("联合静态权重必须满足 0 ≤ W ≤ alpha，透明射线 W=0")
    return manifest


def prepare(source: Path, output: Path, evaluate: bool = False, link_inputs: bool = False):
    source, output = Path(source).resolve(), Path(output).resolve()
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / ".git").exists() and (source.is_relative_to(checkout) or output.is_relative_to(checkout)):
        raise ValueError("实验输入和输出必须位于 Git 仓库外")
    if source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("输入和输出目录不得相互包含")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("输出必须为新目录或空目录；保留已有实验现场")
    manifest = validate_inputs(source, evaluate)

    def copy_input(src, dst):
        if link_inputs:
            try:
                os.link(src, dst)
                return dst
            except OSError:
                pass
        return shutil.copy2(src, dst)

    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, output / "inputs", copy_function=copy_input)
    # 使用原 57 帧固定划分；子集只取交集，不因本次评分重新划分。
    ids = manifest["frame_ids"]
    calibration = [raw for raw in ids if raw <= 12 or 112 <= raw <= 115 or 125 <= raw <= 127 or 166 <= raw <= 169]
    write_json(output / "protocol.json", {
        "name": "v9 S1 冻结逐帧编辑的 CPU probe",
        "frame_ids": ids, "calibration_frame_ids": calibration,
        "evaluation_frame_ids": [raw for raw in ids if raw not in calibration],
        "split_origin": "2026-12-03 冻结 57 帧协议；对子集仅求交集",
        "official_57_frame_selected_variant": "repair",
        "new_observed_rgb_used_by_algorithm": False,
        "new_diffusion_calls": 0, "new_scene_training_updates": 0,
        "input_copy_mode": "hardlink_with_copy_fallback" if link_inputs else "copy",
        "human_verdict": None,
    })
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="冻结归档中的 inputs 目录")
    parser.add_argument("--output", type=Path, required=True, help="仓库外的新输出目录")
    parser.add_argument("--evaluate", action="store_true", help="另外读取 observed.png 进行固定域评价")
    parser.add_argument("--link-inputs", action="store_true", help="优先硬链接只读输入，失败时复制")
    args = parser.parse_args(argv)
    try:
        manifest = prepare(args.inputs, args.output, args.evaluate, args.link_inputs)
        build(manifest, args.output)
        guard(manifest, args.output)
        repair(manifest, args.output)
        luma(manifest, args.output)
        if args.evaluate:
            from .evaluation import evaluate
            evaluate(args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"v9 probe: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
