"""只读重放旧对象处理器，保留提取、注册和同帧保护三个阶段。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from .native_reference_composition import register_actor
from .reference_probe import WINDOWS, write


def audit(run, source, exports, output, groups="ABCD", actor_policy="original"):
    run, source, exports, output = (Path(p).resolve() for p in (run, source, exports, output))
    if output.exists():
        raise ValueError(f"保留已有追踪结果：{output}")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (run, source, exports)):
        raise ValueError("追踪结果必须与输入和正式导出目录分开")
    sys.path.insert(0, str(source / "vehicle"))
    sys.path.insert(0, str(source / "ops/scene"))
    rows = []
    for group in groups:
        for raw in [raw for sequence in WINDOWS.values() for raw in sequence]:
            if raw in (0, 119):
                continue
            folder = output / group / f"{raw:03d}"
            folder.mkdir(parents=True)
            stages = []

            def sink(name, array):
                Image.fromarray(array).save(folder / f"{name}.png")
                stages.append(name)

            failure = None
            try:
                result, record = register_actor(run, source, group, raw, stage_sink=sink, actor_policy=actor_policy)
            except ValueError as error:
                if group == "A":
                    raise
                failure = str(error)
                with Image.open(run / f"assets/{raw:03d}/native_a20_rgba.png") as image:
                    result = np.asarray(image.convert("RGBA"))
                sink("registered", result)
                record = {"source": "original_native_fallback", "failure": failure}
            with Image.open(exports / group / f"{raw:03d}/a20.png") as image:
                golden = np.asarray(image.convert("RGBA"))
            error = int(np.abs(result.astype(int) - golden.astype(int)).max())
            if error:
                raise ValueError(f"{group} raw{raw:03d} 与正式对象不一致：{error}")
            item = {"group": group, "raw": raw, "stages": stages, "replay_max_pixel_error": error,
                    "fallback": failure is not None, "processing": record, "human_verdict": None}
            write(folder / "trace.json", item)
            rows.append(item)
    summary = {"mode": "CPU_STAGE_REPLAY", "actor_policy": actor_policy, "rows": rows, "frames": len(rows),
               "max_pixel_error": max(row["replay_max_pixel_error"] for row in rows),
               "fallback_count": sum(row["fallback"] for row in rows),
               "new_model_calls": 0, "human_verdict": None}
    write(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "source", "exports", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    parser.add_argument("--actor-policy", choices=("original", "uniform_foreground_seed", "adjacent_foreground_components"), default="original")
    args = parser.parse_args(argv)
    result = audit(args.run, args.source, args.exports, args.output, args.groups, args.actor_policy)
    print({key: value for key, value in result.items() if key != "rows"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
