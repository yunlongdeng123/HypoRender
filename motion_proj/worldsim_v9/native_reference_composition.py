"""调用冻结现场的对象注册与原生可见贡献合成；结果只写独立目录。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .reference_probe import prediction, read, write
from .reference_matte_policy import adjacent_foreground_components, uniform_foreground_seed
from .visibility import aligned_delta


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _vehicle_module(source, original_record):
    # 使用 A 组原本已记录的处理版本，避免把新 matte 算法混入条件对照。
    wanted = original_record["pipeline_sha256"]
    candidates = list((source / "vehicle").glob("process*.py"))
    candidates.append(source / "vehicle/cpu_revisions" / wanted / "process.py")
    for path in candidates:
        if not path.is_file():
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() == wanted:
            if str(source / "vehicle") not in sys.path:
                sys.path.insert(0, str(source / "vehicle"))
            if str(path.parent) not in sys.path:
                sys.path.insert(0, str(path.parent))
            return _module("reference_vehicle_" + wanted[:12], path), path
    raise FileNotFoundError(f"缺少 A 组原对象处理版本：{wanted}")


def register_actor(run, source, group, raw, stage_sink=None, actor_policy="original"):
    folder = run / f"assets/{raw:03d}"
    if raw in (0, 119):
        with Image.open(run / prediction(group, "a20", raw)) as image:
            return np.asarray(image.convert("RGBA")).copy(), {"bypass": "empty" if raw == 0 else "approved_anchor"}
    original = read(folder / "original_object_postprocess.json")
    module, code_path = _vehicle_module(source, original)
    if actor_policy not in ("original", "uniform_foreground_seed", "adjacent_foreground_components"):
        raise ValueError(f"未知对象处理策略：{actor_policy}")
    policy = (uniform_foreground_seed(module) if actor_policy == "uniform_foreground_seed" else
              adjacent_foreground_components(module) if actor_policy == "adjacent_foreground_components" else {"name": "original"})
    edited_path = run / prediction(group, "a20", raw)
    current = module.rgba(edited_path)
    conditioning = module.rgba(folder / "a20_model.png")
    native = module.rgba(folder / "native_a20_rgba.png")
    cutout, matte = module.cutout(current)
    branch = original["layer"]
    if branch == "roi" and matte["mode"] in ("native_unchanged", "native_alpha_exterior_cleanup") and hasattr(module, "open_baked_white_gap"):
        cutout, gap = module.open_baked_white_gap(cutout)
        if gap:
            matte = {**matte, "baked_white_gap": gap}
    if stage_sink is not None:
        stage_sink("cutout", cutout)
    options = {"keep_native_upper": branch == "roi"} if "keep_native_upper" in inspect.signature(module.fit).parameters else {}
    scale, shift, registration = module.fit(conditioning, cutout, **options)
    if branch == "roi":
        mapping = read(source / "roi/input_manifest.json")[f"raw{raw:03d}"]
        shift = (shift + .5) / mapping["scale"] - .5 + np.asarray(mapping["crop_xywh"][:2])
        scale /= mapping["scale"]
    result = module.warp(cutout, scale, shift)
    if stage_sink is not None:
        stage_sink("registered_pre_upper", result)
    audit = {"source_layer": branch, "postprocess_source": str(code_path), "postprocess_policy": policy, "matte": matte,
             "registration": registration, "scale": float(scale), "shift": shift.tolist(),
             "appearance_proxy": module.appearance(cutout), "human_verdict": None}
    if original.get("same_frame_upper_preservation"):
        result, audit["same_frame_upper_preservation"] = module.keep_source_upper(native, result)
    if stage_sink is not None:
        stage_sink("registered", result)
    if group == "A" and actor_policy == "original":
        # A 组处理本身必须先重放到原已接受的对象 PNG，才能用于条件强控制。
        with Image.open(source / f"vehicle/final/raw{raw:03d}.png") as image:
            golden = np.asarray(image.convert("RGBA"))
        error = int(np.abs(result.astype(int) - golden.astype(int)).max())
        audit["A_actor_replay_max_error"] = error
        if error:
            raise ValueError(f"raw{raw:03d} A 组对象注册回放差 {error}")
        with Image.open(run / f"groups/A/04_composite/{raw:03d}/a20.png") as image:
            selected = np.asarray(image.convert("RGBA"))
        audit["A_vs_archived_selected_actor_max_error"] = int(np.abs(result.astype(int)-selected.astype(int)).max())
    return result, audit


def compose(run, source, group, raw, output, allow_partial_smoke=False, actor_policy="original"):
    run, source, output = (Path(path).resolve() for path in (run, source, output))
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("输出不得写入或包含冻结来源现场")
    dest = output / f"{raw:03d}"
    if dest.exists():
        raise ValueError(f"保留已有合成结果：{dest}")
    for layer in ("static", "a20"):
        path = run / prediction(group, layer, raw)
        if not path.is_file():
            raise ValueError(f"预测未完成：{path}")
    sys.path.insert(0, str(source / "vehicle"))
    sys.path.insert(0, str(source / "ops/scene"))
    if "publish" in sys.modules:
        p = sys.modules["publish"]
        if Path(p.__file__).resolve() != source / "ops/scene/publish.py":
            raise ValueError("已有其他同名合成模块")
    else:
        p = _module("publish", source / "ops/scene/publish.py")
    try:
        actor, actor_audit = register_actor(run, source, group, raw, actor_policy=actor_policy)
    except ValueError as error:
        if group == "A":
            raise
        # 沿用原处理器的失败语义；回退必须计作质量失败，不能冒充修复成功。
        with Image.open(run / f"assets/{raw:03d}/native_a20_rgba.png") as image:
            actor = np.asarray(image.convert("RGBA")).copy()
        actor_audit = {"source": "original_native_fallback", "quality_floor_pass": False,
                       "failure": str(error), "human_verdict": None}
    with Image.open(run / prediction(group, "static", raw)) as image:
        edited = np.asarray(image.convert("RGB"))
    with Image.open(run / f"assets/{raw:03d}/static_model.png") as image:
        primary = np.asarray(image.convert("RGB"))
    if raw == 119:
        # 认可的整帧锚点是最终展示旁路，不能与 1536 模型网格直接相减。
        dest.mkdir(parents=True)
        for name in ("static.png", "a20.png", "joint.png", "delete_a9.png"):
            with Image.open(run / f"groups/A/04_composite/119/{name}") as image:
                image.save(dest / name)
        report = {"raw": raw, "group": group, "bypass": "approved_full_frame_anchor", "contains_observed_rgb": False,
                  "native_float_compositor": True, "predictions": {layer: prediction(group, layer, raw) for layer in ("static", "a20")}}
        write(dest / "provenance.json", report)
        return report
    delta = aligned_delta(edited, primary, (480, 320))
    frame = p.LAYERS / f"{raw:03d}"
    with np.load(frame / "layers_float32.npz", allow_pickle=False) as archive:
        z = {name: archive[name] for name in archive.files if name.startswith(("owner", "joint_", "delete_a9_"))}
    old = p.checked_rgba(source / f"a20/model_inputs/raw{raw:03d}.png")
    alpha = z["owner0_alpha"][0]
    supported = np.where(alpha[..., None] > 0, delta, 0)
    native = p.road.rgb8(frame / "static.png").astype("f4") / 255
    displayed = native.astype("f8") + supported
    z["owner0_rgb"] = z["owner0_rgb"].astype("f8") + supported.transpose(2, 0, 1)
    captured = {}
    old_png, old_goldens = p.png, p.OLD
    dest.mkdir(parents=True)

    def capture(path, array):
        captured[path.name] = p.disp(array)

    try:
        p.png = capture
        p.OLD = dest / "no_historical_golden_for_new_prediction"
        qa = {setting: p.per_view(z, old, actor, displayed, delta, None, None, setting, dest, frame, new_policy=True)
              for setting in ("keep", "remove_a9")}
    finally:
        p.png, p.OLD = old_png, old_goldens
    for setting, name in (("keep", "joint"), ("remove_a9", "delete_a9")):
        Image.fromarray(captured[setting + ".png"]).save(dest / (name + ".png"))
        Image.fromarray(captured[setting + "_fixed.png"]).save(dest / (name + "_fixed_alpha.png"))
    Image.fromarray(p.disp(displayed)).save(dest / "static.png")
    Image.fromarray(actor).save(dest / "a20.png")
    report = {"raw": raw, "group": group, "native_float_compositor": True, "contains_observed_rgb": False,
              "predictions": {layer: prediction(group, layer, raw) for layer in ("static", "a20")},
              "source": str(source), "source_compositor": str(Path(p.__file__)), "actor": actor_audit, "views": qa,
              "scope": "native float weights and released old support; changed contours retain original 2D preview semantics",
              "engineering_smoke": allow_partial_smoke, "actor_policy": actor_policy, "human_verdict": None}
    write(dest / "provenance.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--group", choices=list("ABCD"), required=True)
    parser.add_argument("--frames", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actor-policy", choices=("original", "uniform_foreground_seed", "adjacent_foreground_components"), default="original")
    args = parser.parse_args(argv)
    for raw in args.frames:
        compose(args.run, args.source, args.group, raw, args.output, actor_policy=args.actor_policy)
        print(f"COMPOSED {args.group} raw{raw:03d}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
