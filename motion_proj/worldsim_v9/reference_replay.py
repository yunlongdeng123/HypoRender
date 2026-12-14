"""从仓库外原始预测重放原生合成、阶段追踪、评价与离线回放。"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from .native_reference_composition import compose
from .reference_evaluation import evaluate
from .reference_postprocess_audit import audit
from .reference_probe import WINDOWS, prediction, write
from .reference_report import build


def replay(run, source_jobs, output, groups=("A", "B", "C", "D"), matte_control=False):
    run, source_jobs, output = (Path(p).resolve() for p in (run, source_jobs, output))
    source = source_jobs / "S1_dual_qwen_199_20261202"
    source_s1 = source_jobs / "shadow_takeover_20261201"
    for original in (run, source_jobs):
        if output.is_relative_to(original) or original.is_relative_to(output):
            raise ValueError("输出与冻结输入不得互相包含")
    if output.exists():
        raise ValueError(f"保留已有重放结果：{output}")
    ids = [raw for sequence in WINDOWS.values() for raw in sequence]
    required = [run / name for name in ("manifest.json", "assets/ground.json", "assets/observation_masks.npz")]
    required += [run / prediction(group, layer, raw) for group in groups for layer in ("static", "a20") for raw in ids]
    required += [source / "ops/scene/publish.py"]
    missing = [p for p in required if not p.is_file()]
    if missing:
        raise ValueError(f"缺少 {len(missing)} 项重放资产，首项：{missing[0]}")
    started = time.monotonic()
    output.mkdir(parents=True)
    policies = [("original", "native_exports", "postprocess", "metrics")]
    if matte_control:
        policies.append(("adjacent_foreground_components", "matte_components", "matte_postprocess", "matte_metrics"))
    processing = []
    for policy, exports, traces, metrics in policies:
        phase_start = time.monotonic()
        for group in groups:
            for raw in ids:
                compose(run, source, group, raw, output / exports / group, actor_policy=policy)
            print(f"COMPOSED {policy} {group} {len(ids)} frames", flush=True)
        result = audit(run, source, output / exports, output / traces, groups, actor_policy=policy)
        evaluate(run, output / exports, source_s1, output / metrics, groups)
        processing.append({"policy": policy, "seconds": time.monotonic()-phase_start,
                           "traced_objects": result["frames"], "trace_max_pixel_error": result["max_pixel_error"],
                           "fallback_count": result["fallback_count"]})
    evidence = {"mode": "CPU_REPLAY_FROM_ARCHIVED_PREDICTIONS", "groups": list(groups), "frames_per_group": len(ids),
                "new_model_calls": 0, "new_training_updates": 0, "source_jobs": str(source_jobs),
                "processing": processing, "human_verdict": None}
    build(run, output / "native_exports", output / "metrics", output / "report", evidence=evidence,
          findings="由已归档原始预测进行 CPU 重放。生成条件、正式结果与事后透明提取对照分别记录。",
          postprocess=output / "postprocess", matte_exports=output / "matte_components" if matte_control else None,
          matte_metrics=output / "matte_metrics" if matte_control else None,
          matte_postprocess=output / "matte_postprocess" if matte_control else None, source_s1=source_s1)
    evidence["seconds"] = time.monotonic()-started
    write(output / "replay.json", evidence)
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "source-jobs", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    parser.add_argument("--matte-control", action="store_true", help="另存事后 CPU 前景连通域对照")
    args = parser.parse_args(argv)
    result = replay(args.run, args.source_jobs, args.output, args.groups, args.matte_control)
    print({key: value for key, value in result.items() if key != "processing"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
