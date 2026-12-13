"""扩展已验收的 C 固定参考基线；复用旧帧，独立保存新增推理。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .reference_probe import prediction, read, write

WINDOWS = {"opening": list(range(100)), "removal": list(range(112, 120))}


def duplicate(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def prepare(root, original, source):
    root, original, source = map(lambda p: Path(p).resolve(), (root, original, source))
    if root.exists() and any(root.iterdir()):
        raise ValueError("扩展现场必须新建；保留旧结果")
    if root.is_relative_to(source) or root.is_relative_to(original):
        raise ValueError("输出不得覆盖来源")
    oldrun = original / "run"
    old = read(oldrun / "manifest.json")
    oldids = sorted({j["raw"] for j in old["jobs"] if j["group"] == "C"})
    ids = [raw for seq in WINDOWS.values() for raw in seq]
    newids = sorted(set(ids) - set(oldids))
    layers = source.parent / "shadow_takeover_20261201/runs/S1/interfaces/010000"
    # 缺文件先报错，不创建部分可运行协议。
    for raw in newids:
        for path in [layers / f"{raw:03d}/layers_float32.npz",
                     source / f"static/model_inputs/raw{raw:03d}.png",
                     source / f"a20/model_inputs/raw{raw:03d}.png"]:
            if not path.is_file():
                raise FileNotFoundError(path)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("poses.npz", "vehicle_regions.npz", "ground.json", "observation_masks.npz"):
        duplicate(oldrun / "assets" / name, root / "assets" / name)
    shutil.copytree(oldrun / "assets/references", root / "assets/references")
    templates = {j["layer"]: j for j in old["jobs"] if j["group"] == "C" and j["raw"] == 1}
    full_policy = read(source / "vehicle/final/raw057.json")
    jobs, reused, policies = [], [], {}
    for raw in ids:
        folder = root / f"assets/{raw:03d}"
        if raw in oldids:
            shutil.copytree(oldrun / f"assets/{raw:03d}", folder)
            for layer in ("static", "a20"):
                rel = prediction("C", layer, raw)
                for suffix in (".png", ".json"):
                    duplicate((oldrun / rel).with_suffix(suffix), (root / rel).with_suffix(suffix))
            shutil.copytree(original / f"native_exports/C/{raw:03d}", root / f"exports/C/{raw:03d}")
            reused.append({"raw": raw, "kind": "previous_C_output_byte_copy", "source": str(original)})
        else:
            folder.mkdir(parents=True)
            record = source / f"vehicle/final/raw{raw:03d}.json"
            if record.exists():
                policy = read(record)
                branch = policy["layer"]
                policy_origin = str(record)
            else:
                # 旧逐帧队列已关闭。新帧采用 raw057 已运行的全画布处理器，
                # 只继承算法选项，不伪造已生成记录或人工评价。
                branch = "a20"
                policy = {"layer": branch, "pipeline_sha256": full_policy["pipeline_sha256"],
                          "same_frame_upper_preservation": full_policy.get("same_frame_upper_preservation", False),
                          "kind": "inherited_postprocess_policy_not_generation_receipt", "raw": raw}
                policy_origin = str(source / "vehicle/final/raw057.json")
            policies[str(raw)] = {"source_layer": branch, "postprocess_policy_origin": policy_origin,
                                  "same_frame_upper_preservation": bool(policy.get("same_frame_upper_preservation"))}
            write(folder / "original_object_postprocess.json", policy)
            duplicate(source / f"static/model_inputs/raw{raw:03d}.png", folder / "static_model.png")
            duplicate(source / f"{branch}/model_inputs/raw{raw:03d}.png", folder / "a20_model.png")
            duplicate(layers / f"{raw:03d}/static.png", folder / "native_static.png")
            duplicate(source / f"a20/model_inputs/raw{raw:03d}.png", folder / "native_a20_rgba.png")
            with np.load(layers / f"{raw:03d}/layers_float32.npz", allow_pickle=False) as z:
                np.savez_compressed(folder / "geometry.npz", static_depth_m=z["owner0_depth"][0]/.018849925866127507,
                                    static_alpha=z["owner0_alpha"][0], keep_static_weight=z["joint_visible_owners"][0],
                                    remove_a9_static_weight=z["delete_a9_visible_owners"][0])
            for layer in ("static", "a20"):
                job = copy.deepcopy(templates[layer])
                job.update(raw=raw, window="opening", primary=f"assets/{raw:03d}/{layer}_model.png",
                           output=prediction("C", layer, raw), source_layer=branch if layer == "a20" else "static")
                jobs.append(job)
        # 评价域只用冻结原生车辆支撑；不把新的生成轮廓反馈给评分掩码。
        duplicate(folder / "native_a20_rgba.png", root / f"groups/A/04_composite/{raw:03d}/a20.png")
        # N 是当前最佳重建本身，不是原逐帧扩散 A。
        native = root / f"exports/N/{raw:03d}"
        for field in ("static", "joint", "delete_a9"):
            duplicate(layers / f"{raw:03d}/{field}.png", native / f"{field}.png")
        duplicate(folder / "native_a20_rgba.png", native / "a20.png")
        duplicate(folder / "native_static.png", root / prediction("N", "static", raw))
    manifest = copy.deepcopy(old)
    manifest.update(task_id="WS-V9-FIXED-REFERENCE-108-20261204", status="PREPARED",
                    windows=WINDOWS, jobs=jobs, reused_frames=reused, new_frame_ids=newids,
                    frame_ids=ids, object_policy=policies, history_disabled=True)
    manifest["resources"] = {"planned_edit_calls": len(jobs), "reused_edit_calls": 35,
                             "actual_edit_calls": 0, "engineering_smoke_calls": 6, "new_training_updates": 0}
    write(root / "manifest.json", manifest)
    smoke = root.parent / "smoke"
    smoke.mkdir()
    shutil.copytree(root / "assets", smoke / "assets", copy_function=lambda a, b: __import__("os").link(a, b))
    shutil.copytree(root / "groups/A", smoke / "groups/A", copy_function=lambda a, b: __import__("os").link(a, b))
    pilot = copy.deepcopy(manifest)
    pilot["jobs"] = [j for j in jobs if j["raw"] in (11, 12, 57)]
    pilot["engineering_only"] = True
    assert len(pilot["jobs"]) == 6
    write(smoke / "manifest.json", pilot)
    write(root.parent / "contract.json", {
        "task_id": manifest["task_id"], "frame_ids": ids, "new_frame_ids": newids,
        "same_model_prompt_reference_seed_and_40_steps_as_C19": True,
        "seed": 42, "formal_calls": len(jobs), "formal_steps": len(jobs)*40,
        "smoke_calls": 6, "smoke_steps": 240, "smoke_resume_after_calls": 4,
        "smoke_frames": [11, 12, 57], "reused_frames": oldids, "reused_formal_calls": 35,
        "smoke_acceptance": "finite RGBA, actual shared memory, process restart/resume, native composition, evaluation, formal first prediction replay",
        "memory_gate_free_gib": 23, "per_process_cap_gib": 22, "if_memory_insufficient": "STOP_NOT_QUEUE_OR_PREEMPT",
        "power_policy": "KEEP_ON", "old_199_controller_resumed": False, "history_probe": "DEFERRED_BY_USER",
        "source_checkpoint_sha256": "f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428",
        "human_verdict": None, "failure_ledger_refs": ["V82-F01", "V82-F06"], "failure_ledger_delta": "none"})
    return manifest


def finalize_frame(root, source, raw):
    from .native_reference_composition import compose
    root = Path(root)
    dest = root / f"exports/C/{raw:03d}"
    if not dest.exists():
        compose(root, source, "C", raw, root / "exports/C")
    with Image.open(dest / "a20.png") as im:
        alpha = im.convert("RGBA").getchannel("A")
        alpha.save(dest / "a20_alpha.png")
    return read(dest / "provenance.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args(argv)
    result = prepare(args.root, args.original, args.source)
    print({"frames": len(result["frame_ids"]), "new_calls": len(result["jobs"])})


if __name__ == "__main__":
    main()
