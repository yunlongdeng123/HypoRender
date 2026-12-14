"""准备冻结提示词、共享外观和因果历史的 A–D 对照；不加载 GPU 模型。"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .local_edit import correspondence, sample

WINDOWS = {"opening": list(range(11)), "removal": list(range(112, 120))}
LAYERS = ("static", "a20")
VERSIONS = {"appearance": "black-pickup-clean-road-v1", "geometry": "frozen-S1-v1"}
STATE = {"static": "independent_static_without_actors", "a20": "independent_A20_only"}
PROMPTS = {
    "static": (
        "编辑第一张图像中的独立静态街景层，清除道路上的车辆残影、银白色车形、紫红色污染和车辆关联阴影，"
        "恢复与周围一致的沥青路面。保留当前机位、道路布局、真实标线、路缘、树木投影、交通设施和远景。"
        "后续图像若存在，第二张仅提供固定道路材质与色彩参考，第三张仅提供历史外观参考；"
        "输出的空间布局、视角和可见性始终由第一张确定。历史图像中的标线和阴影位置不直接复制到当前帧。"
    ),
    "a20": (
        "编辑第一张透明图像中的同一辆黑色皮卡，清除银白色车辆叠影并补全受影响的车尾、后保险杠和轮胎。"
        "保留本帧已可见车身、红色灯带、车型身份、位置、尺度、朝向和光照，轮间与车外区域保持纯白背景。"
        "后续图像若存在，第二张仅提供固定车辆身份参考，第三张仅提供历史外观参考；"
        "输出的姿态、轮廓和可见性始终由第一张确定。"
    ),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    return dest


def prediction(group, layer, raw):
    stage = "02_background" if layer == "static" else "03_object"
    return f"groups/{group}/{stage}/raw{raw:03d}.png"


def image_info(path):
    with Image.open(path) as image:
        result = {"mode": image.mode, "size": list(image.size)}
        if image.mode == "RGBA":
            result["alpha_extrema"] = list(image.getchannel("A").getextrema())
    return result


def _fresh_output(source, frozen, output):
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / ".git").exists() and output.is_relative_to(checkout):
        raise ValueError("实验资产放在 Git 仓库外")
    for original in (source, frozen):
        if output.is_relative_to(original) or original.is_relative_to(output):
            raise ValueError("输出与原始现场不得互相包含")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("保留已有现场；输出必须新建或为空")


def prepare(source, frozen, output, windows=None, groups=("B", "C", "D")):
    """复制真实 A 组；B–D 只登记任务，不把已有结果伪装成新推理。"""
    source, frozen, output = (Path(p).resolve() for p in (source, frozen, output))
    _fresh_output(source, frozen, output)
    baseline = read(frozen / "manifest.json")
    windows = WINDOWS if windows is None else windows
    ids = [raw for frames in windows.values() for raw in frames]
    if not set(ids).issubset(baseline["frame_ids"]):
        raise ValueError("冻结输入缺少指定窗口")
    object_sources = {}
    for raw in ids:
        info = read(source / f"vehicle/final/raw{raw:03d}.json")
        object_sources[raw] = info.get("layer", "a20")
        if object_sources[raw] not in ("a20", "roi"):
            raise ValueError("未知的原始对象输入组织")
    # 先核对关键资产，再创建现场。observed.png 不进入条件构建。
    shared_assets = ("poses.npz", "vehicle_regions.npz", "ground.json", "observation_masks.npz")
    required = [frozen / name for name in shared_assets]
    for raw in ids:
        folder = frozen / f"frames/{raw:03d}"
        required.extend(folder / name for name in (
            "geometry.npz", "native_static.png", "native_a20_rgba.png", "joint.png", "delete_a9.png", "static.png", "a20.png"))
        for layer in LAYERS:
            original_layer = object_sources[raw] if layer == "a20" else layer
            required.append(source / original_layer / f"model_inputs/raw{raw:03d}.png")
            # raw000 A20 为空；raw119 使用已认可透明素材，原本没有新对象预测。
            if not (layer == "a20" and raw in (0, 119)):
                required.extend((source / original_layer / f"edited/raw{raw:03d}.png",
                                 source / original_layer / f"edited/raw{raw:03d}.json",
                                 source / original_layer / f"prompts/raw{raw:03d}/prompt.json"))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"缺少 {len(missing)} 项源资产，首项：{missing[0]}")
    if baseline["frames"]["119"]["baseline_contains_observed_rgb"]:
        raise ValueError("固定道路外观锚点不能包含观测 RGB 后处理")
    output.mkdir(parents=True, exist_ok=True)
    for name in shared_assets:
        copy(frozen / name, output / "assets" / name)
    for raw in ids:
        folder = frozen / f"frames/{raw:03d}"
        for name in ("geometry.npz", "native_static.png", "native_a20_rgba.png"):
            copy(folder / name, output / f"assets/{raw:03d}" / name)
        for name in ("static.png", "a20.png", "joint.png", "delete_a9.png"):
            copy(folder / name, output / f"groups/A/04_composite/{raw:03d}" / name)
        write(output / f"groups/A/04_composite/{raw:03d}/provenance.json", {
            "kind": "archived_selected_composite", "raw": raw,
            "contains_observed_rgb": baseline["frames"][str(raw)]["baseline_contains_observed_rgb"],
            "source": str(folder), "used_as_model_condition": False,
        })
    # 固定参考只在 raw119 提取一次；外观锚点可来自片段末尾，不冒充因果历史。
    road_crop = [60, 245, 124, 309]
    with Image.open(frozen / "frames/119/static.png") as image:
        target = output / "assets/references/road.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").crop(road_crop).save(target)
    with Image.open(frozen / "frames/119/a20.png") as image:
        rgba = image.convert("RGBA")
        bbox = rgba.getchannel("A").getbbox()
        if bbox is None:
            raise ValueError("固定车辆身份锚点为空")
        crop = rgba.crop((max(0, bbox[0]-8), max(0, bbox[1]-8), min(rgba.width, bbox[2]+8), min(rgba.height, bbox[3]+8)))
        size = tuple(math.ceil(v/32)*32 for v in crop.size)
        padded = Image.new("RGBA", size)
        padded.paste(crop, ((size[0]-crop.width)//2, (size[1]-crop.height)//2))
        padded.save(output / "assets/references/identity.png")

    jobs = []
    for window, frames in windows.items():
        for raw in frames:
            for layer in LAYERS:
                original_layer = object_sources[raw] if layer == "a20" else layer
                primary = f"assets/{raw:03d}/{layer}_model.png"
                copy(source / original_layer / f"model_inputs/raw{raw:03d}.png", output / primary)
                if layer == "a20":
                    copy(source / f"vehicle/final/raw{raw:03d}.json", output / f"assets/{raw:03d}/original_object_postprocess.json")
                if layer == "a20" and image_info(output / primary)["mode"] != "RGBA":
                    raise ValueError("对象主条件必须保留 RGBA")
                skip = "approved_anchor" if raw == 119 else ("empty_native_A20" if layer == "a20" and raw == 0 else None)
                raw_skip = layer == "a20" and raw in (0, 119)
                original = frozen / f"frames/{raw:03d}/a20.png" if raw_skip else source / original_layer / f"edited/raw{raw:03d}.png"
                a_dest = output / prediction("A", layer, raw)
                copy(original, a_dest)
                if not raw_skip:
                    copy(source / original_layer / f"edited/raw{raw:03d}.json", a_dest.with_suffix(".source.json"))
                    pe = read(source / original_layer / f"prompts/raw{raw:03d}/prompt.json")
                    a_prompt = pe["rewritten_prompt"]
                else:
                    a_prompt = None
                write(a_dest.with_suffix(".json"), {"status": "archived_bypass" if raw_skip else "archived_raw_prediction",
                      "prompt": a_prompt, "ordered_images": [{"role": "current_geometry", "path": primary}],
                      "source": str(original), "raw_prediction_before_postprocessing": not raw_skip})
                for group in groups:
                    dest = prediction(group, layer, raw)
                    job = {"group": group, "window": window, "raw": raw, "layer": layer,
                           "primary": primary, "prompt": PROMPTS[layer], "output": dest,
                           "state": STATE[layer], "versions": VERSIONS.copy(), "bypass": skip,
                           "source_layer": original_layer}
                    if skip:
                        copy(frozen / f"frames/{raw:03d}/{'static.png' if layer == 'static' else 'a20.png'}", output / dest)
                        write((output / dest).with_suffix(".json"), {"status": "bypass", "reason": skip, "job": job})
                    jobs.append(job)
    manifest = {
        "task_id": "WS-V9-S1-REFERENCE-CONDITIONS-20261203", "status": "CPU_PREPARED_GPU_NOT_RUN",
        "windows": windows, "jobs": jobs, "seed": 42, "num_inference_steps": 40,
        "sampling": {"true_cfg_scale": 1.0, "negative_prompt": None, "output_resolution": 1024, "use_kv_cache": True},
        "model_recipe": read(Path(__file__).resolve().parents[2] / "docs/v9/QWEN_RECIPE.json"),
        "references": {"static": "assets/references/road.png", "a20": "assets/references/identity.png"},
        "reference_origin": {"raw": 119, "kind": "fixed_external_appearance_anchor", "road_crop_xyxy": road_crop,
                             "anchor_in_evaluation": False, "new_observed_rgb": False},
        "history": {"maximum_frame_gap": 2, "max_references": 1, "static_min_coverage": 0.6,
                    "static_min_pixels": 1000, "a20_max_center_shift_px": 32, "a20_min_bbox_iou": 0.5,
                    "semantic_quality": "unreviewed_generated_prediction"},
        "resources": {"planned_edit_calls": sum(j["bypass"] is None for j in jobs),
                      "actual_edit_calls": 0, "new_training_updates": 0},
        "final_compositor": "existing_native_float_owner_compositor; export required, no 2D alpha substitute",
        "query_only_assets": ["assets/observation_masks.npz"],
        "human_verdict": None, "problem_solved": False,
        "failure_ledger_refs": ["V82-F01", "V82-F06"], "failure_ledger_delta": "none",
    }
    write(output / "manifest.json", manifest)
    write(output / "01_geometry.json", {"kind": "frozen_inputs", "frame_ids": ids,
          "model_inputs": {str(raw): {layer: f"assets/{raw:03d}/{layer}_model.png" for layer in LAYERS} for raw in ids},
          "cameras": "assets/poses.npz", "vehicle_regions": "assets/vehicle_regions.npz", "ground": "assets/ground.json",
          "query_only_masks": "assets/observation_masks.npz",
          "geometry": {str(raw): f"assets/{raw:03d}/geometry.npz" for raw in ids}})
    return manifest


def _frame(root, raw):
    with np.load(root / f"assets/{raw:03d}/geometry.npz", allow_pickle=False) as archive:
        geometry = {name: archive[name] for name in archive.files}
    with Image.open(root / f"assets/{raw:03d}/native_static.png") as image:
        native = np.asarray(image.convert("RGB"))
    return {"raw": raw, "geometry": geometry, "native": native}


def history_geometry(root, current, donor, layer, settings):
    """几何有效性只读冻结重建；分母覆盖率随结果一起记录。"""
    root = Path(root)
    if layer == "a20":
        boxes = []
        for raw in (current, donor):
            with Image.open(root / f"assets/{raw:03d}/native_a20_rgba.png") as image:
                boxes.append(image.getchannel("A").getbbox())
        if any(box is None for box in boxes):
            return {"eligible": False, "reason": "empty_native_actor"}
        a, b = (np.asarray(box, dtype=float) for box in boxes)
        overlap = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
        union = np.prod(a[2:]-a[:2]) + np.prod(b[2:]-b[:2]) - overlap
        iou = float(overlap / union)
        shift = float(np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2))
        return {"eligible": iou >= settings["a20_min_bbox_iou"] and shift <= settings["a20_max_center_shift_px"],
                "score": iou, "native_bbox_iou": iou, "native_center_shift_px": shift,
                "validity_scope": "screen_space_actor_support; not hidden part correspondence"}
    frame, other = _frame(root, current), _frame(root, donor)
    with np.load(root / "assets/poses.npz", allow_pickle=False) as z:
        poses = {name: z[name] for name in z.files}
    xy, valid = correspondence(frame, other, poses)
    with np.load(root / "assets/vehicle_regions.npz", allow_pickle=False) as z:
        vehicles = np.unpackbits(z["regions_packed"], axis=-1)[..., :480].astype(bool)
    support = ((np.arange(320)[:, None] >= 176) & (frame["geometry"]["static_alpha"] > .8) & ~vehicles[current])
    donor_support = (other["geometry"]["static_alpha"] > .8) & ~vehicles[donor]
    valid &= support & (sample(donor_support.astype(float), xy) > .999)
    count, denominator = int(valid.sum()), int(support.sum())
    coverage = count / denominator if denominator else 0.0
    return {"eligible": count >= settings["static_min_pixels"] and coverage >= settings["static_min_coverage"],
            "score": coverage, "valid_pixels": count, "support_pixels": denominator, "coverage": coverage}


def select_history(job, candidates, maximum_gap=2, required_group="D"):
    """先按版本、状态、窗口及时间过滤，禁止未来帧和其他组输出回流。"""
    valid = []
    for item in candidates:
        if (item.get("group") == required_group and item.get("window") == job["window"] and
                item.get("layer") == job["layer"] and item.get("state") == job["state"] and
                item.get("versions") == job["versions"] and item.get("completed") is True and
                item.get("is_prediction") is True and
                0 < job["raw"] - item["raw"] <= maximum_gap and item.get("geometry", {}).get("eligible")):
            valid.append(item)
    return max(valid, key=lambda item: (item["geometry"]["score"], item["raw"]), default=None)


def conditions(root, manifest, job):
    if manifest.get("history_policy") in ("aligned_local_input_v1", "aligned_local_fixed_seed_v1", "aligned_dual_stream_v1") and job["group"] == "D":
        from .history_prior import conditions as local_conditions
        return local_conditions(root, manifest, job)
    root = Path(root)
    ordered = [{"role": "current_geometry", "path": job["primary"]}]
    history, candidates = None, []
    if job["group"] in "CD":
        ordered.append({"role": "fixed_appearance", "path": manifest["references"][job["layer"]]})
    if job["group"] == "D":
        for raw in manifest["windows"][job["window"]]:
            if not 0 < job["raw"] - raw <= manifest["history"]["maximum_frame_gap"]:
                continue
            path = prediction("D", job["layer"], raw)
            record = (root / path).with_suffix(".json")
            if not (root / path).is_file() or not record.is_file():
                continue
            saved = read(record)
            candidate = {**saved.get("job", {}), "completed": saved.get("status") == "prediction_complete",
                         "is_prediction": saved.get("raw_prediction_before_postprocessing") is True, "path": path}
            candidate["geometry"] = history_geometry(root, job["raw"], raw, job["layer"], manifest["history"])
            candidates.append(candidate)
        history = select_history(job, candidates, manifest["history"]["maximum_frame_gap"])
        if history:
            ordered.append({"role": "causal_history", "path": history["path"], "raw": history["raw"],
                            "geometry": history["geometry"]})
    return {"job": job, "prompt": job["prompt"], "ordered_images": ordered,
            "history_candidates": candidates, "history_fallback_to_C": job["group"] == "D" and history is None,
            "seed": call_seed(manifest, job), "num_inference_steps": manifest["num_inference_steps"],
            "sampling": manifest["sampling"], "model_recipe": manifest["model_recipe"]}


def call_seed(manifest, job):
    policy = manifest.get("seed_policy")
    if policy is None:
        return manifest["seed"]
    if policy != "unique_frame_layer_v1":
        raise ValueError("未知 seed 策略")
    return 100003 + 2 * job["raw"] + (job["layer"] == "a20")


def load_conditions(root, call):
    """实际推理与接线检查共用此函数，保持角色顺序和 RGBA。"""
    images = []
    for item in call["ordered_images"]:
        with Image.open(Path(root) / item["path"]) as image:
            images.append(image.copy())
    if call["job"]["layer"] == "a20" and any(image.mode != "RGBA" for image in images):
        raise ValueError("对象条件不能丢弃 alpha")
    return images


def record_composite(root, group, directory):
    """接收原生合成导出；绝不以普通 alpha-over 冒充原生重合成。"""
    if group not in "BCD" or len(group) != 1:
        raise ValueError("只接收 B、C、D 的独立导出")
    root, directory = Path(root).resolve(), Path(directory).resolve()
    manifest = read(root / "manifest.json")
    if directory.is_relative_to(root) or root.is_relative_to(directory):
        raise ValueError("原生导出目录与实验现场必须分离")
    target = root / f"groups/{group}/04_composite"
    if target.exists():
        raise ValueError("保留已有合成导出")
    staged = []
    for raw in [raw for frames in manifest["windows"].values() for raw in frames]:
        folder = directory / f"{raw:03d}"
        receipt = read(folder / "provenance.json")
        expected = {layer: prediction(group, layer, raw) for layer in LAYERS}
        if (receipt.get("native_float_compositor") is not True or receipt.get("raw") != raw or
                receipt.get("predictions") != expected or receipt.get("contains_observed_rgb") is not False):
            raise ValueError(f"raw{raw:03d} 原生来源或预测绑定不匹配")
        for layer, name in expected.items():
            record = read((root / name).with_suffix(".json"))
            if record.get("status") not in ("bypass", "prediction_complete") or not (root / name).is_file():
                raise ValueError(f"raw{raw:03d} {layer} 预测未完成")
        for name in ("joint.png", "delete_a9.png", "static.png", "a20.png"):
            info = image_info(folder / name)
            if info["size"] != [480, 320] or (name == "a20.png" and info["mode"] != "RGBA"):
                raise ValueError(f"无效原生导出：{folder / name}")
        staged.append((raw, folder))
    for raw, folder in staged:
        shutil.copytree(folder, target / f"{raw:03d}")
    write(target / "index.json", {"status": "native_composites_recorded", "frame_count": len(staged),
                                 "source": str(directory), "human_verdict": None})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True, help="原逐帧双层 Qwen 现场")
    prep.add_argument("--frozen", type=Path, required=True, help="冻结 57 帧 inputs")
    prep.add_argument("--output", type=Path, required=True)
    final = commands.add_parser("record-composite")
    final.add_argument("--run", type=Path, required=True)
    final.add_argument("--group", choices=list("BCD"), required=True)
    final.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            manifest = prepare(args.source, args.frozen, args.output)
            print(json.dumps({"status": manifest["status"], **manifest["resources"]}, ensure_ascii=False))
        else:
            record_composite(args.run, args.group, args.directory)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"reference probe: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
