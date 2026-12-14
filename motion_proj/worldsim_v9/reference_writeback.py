"""将既有 repair 规则应用于冻结参考条件预测；独立保存事后 CPU 对照。"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time

from . import pipeline
from .local_edit import LocalEditConfig
from .reference_probe import WINDOWS, prediction, read, write


def build(run, exports, frozen, output, group="C"):
    run, exports, frozen, output = (Path(p).resolve() for p in (run, exports, frozen, output))
    for original in (run, exports, frozen):
        if output.is_relative_to(original) or original.is_relative_to(output):
            raise ValueError("事后对照输出必须与原始结果分开")
    if output.exists():
        raise ValueError(f"保留已有事后对照：{output}")
    ids = [raw for sequence in WINDOWS.values() for raw in sequence]
    required = [run / "assets" / name for name in ("poses.npz", "vehicle_regions.npz", "ground.json")]
    required += [frozen / f"frames/{raw:03d}/native_a9_alpha.png" for raw in ids]
    required += [exports / group / f"{raw:03d}/{name}.png" for raw in ids for name in ("static", "joint", "delete_a9", "a20")]
    missing = [p for p in required if not p.is_file()]
    if missing:
        raise ValueError(f"缺少 {len(missing)} 项来源资产，首项：{missing[0]}")
    started = time.monotonic()
    output.mkdir(parents=True)
    protocol = {"kind": "POST_HOC_FIXED_RULE_TRANSFER", "parent_group": group, "frame_ids": ids,
                "registered_before_this_control_metrics": True, "new_model_calls": 0,
                "new_training_updates": 0, "thresholds_refit": False,
                "inherited_method": "57-frame repair: protected core + weak magenta halo + bounded transition consensus",
                "config": LocalEditConfig().document(), "halo_rule": "source chroma>=3, reduction>=2, max edit>=4; dilate4; transition12",
                "composition": "PNG-level signed correction through measured native W/alpha; not full float renderer replay",
                "observed_rgb_used": False, "human_verdict": None}
    write(output / "protocol.json", protocol)
    (output / "inputs").mkdir()
    for name in ("poses.npz", "vehicle_regions.npz", "ground.json"):
        shutil.copy2(run / "assets" / name, output / "inputs" / name)
    manifest = {"frame_ids": ids, "frames": {str(raw): {"baseline_contains_observed_rgb": False} for raw in ids}}
    for raw in ids:
        source = exports / group / f"{raw:03d}"
        receipt = read(source / "provenance.json")
        if receipt.get("contains_observed_rgb") is not False:
            raise ValueError(f"本对照只接纯生成来源：{source}")
        folder = output / f"inputs/frames/{raw:03d}"
        folder.mkdir(parents=True)
        for name in ("geometry.npz", "native_static.png", "native_a20_rgba.png"):
            shutil.copy2(run / f"assets/{raw:03d}" / name, folder / name)
        shutil.copy2(frozen / f"frames/{raw:03d}/native_a9_alpha.png", folder / "native_a9_alpha.png")
        for name in ("static.png", "joint.png", "delete_a9.png", "a20.png"):
            shutil.copy2(source / name, folder / name)
    write(output / "inputs/manifest.json", manifest)
    write(output / "evidence/frame_audits.json", {str(raw): {} for raw in ids})
    pipeline.repair(manifest, output)
    inherited = read(output / "protocol_chroma_halo_addendum.json")
    inherited["inherited_rationale_from_57_frame_probe"] = inherited.pop("finding")
    inherited["applied_to_reference_group"] = group
    write(output / "protocol_chroma_halo_addendum.json", inherited)
    audits = read(output / "evidence/frame_audits.json")
    for raw in ids:
        source = output / f"variants/repair/{raw:03d}"
        dest = output / f"exports/{group}/{raw:03d}"
        dest.mkdir(parents=True)
        for name in ("static.png", "joint.png", "delete_a9.png", "a20.png"):
            shutil.copy2(source / name, dest / name)
        assert (dest / "a20.png").read_bytes() == (exports / group / f"{raw:03d}/a20.png").read_bytes()
        record = audits[str(raw)]["repair"]
        assert all(record[key] == 0 for key in ("keep_max_error_levels", "core_max_error_levels", "vehicle_guard_max_error_levels"))
        write(dest / "provenance.json", {"raw": raw, "group": group, "posthoc_source_protection": True,
              "native_float_compositor": False, "baseline_native_float_compositor": True,
              "contains_observed_rgb": False, "composition": protocol["composition"],
              "predictions": {layer: prediction(group, layer, raw) for layer in ("static", "a20")},
              "audit": record, "human_verdict": None})
    result = {"group": group, "frames": len(ids), "new_model_calls": 0, "seconds": time.monotonic()-started,
              "all_core_keep_vehicle_checks_pass": True, "a20_unchanged": True, "human_verdict": None}
    write(output / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "exports", "frozen", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--group", choices=list("ABCD"), default="C")
    args = parser.parse_args(argv)
    print(build(args.run, args.exports, args.frozen, args.output, args.group))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
