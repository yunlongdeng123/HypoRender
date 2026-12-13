"""Compile a new ego speed schedule without changing any published branch.

Example:
    python custom_profile.py <new-directory> --peak-speed-delta-mps -1.0
    python custom_profile.py <new-directory> --delta-m 1.0 --hold --peak 80
Pass the resulting directory to Rig and call render("custom", raw).
"""
import argparse
import json
from pathlib import Path

import geometry
import longitudinal
import rig_check


def compile_profile(folder, **options):
    if not __debug__:
        raise RuntimeError("Verification must be enabled")
    plan = longitudinal.generate()
    case = longitudinal.build(**options)
    plan["branches"]["custom"] = case
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "profiles.json").write_bytes(json.dumps(plan,ensure_ascii=False,allow_nan=False,
                                                       separators=(",",":")).encode())
    (folder / "causal.json").write_bytes((geometry.CHECKS / "causal.json").read_bytes())
    report = geometry.build([folder / "profiles.json",folder / "causal.json"])
    s = report["cases"]["custom"]["summary"]
    if not (s["clear"] and s["two_m_longitudinal"] and s["swept_lower_m"] > 0):
        raise ValueError("Custom profile failed geometric validation")
    (folder / "geometry.json").write_bytes((json.dumps(report,sort_keys=True,separators=(",",":"),
                                                      allow_nan=False)+"\n").encode())
    rig_check.run(checks=folder)
    return s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    control = parser.add_mutually_exclusive_group(required=True)
    control.add_argument("--delta-m", type=float)
    control.add_argument("--peak-speed-delta-mps", type=float)
    parser.add_argument("--start", type=int, default=10)
    parser.add_argument("--peak", type=int, default=62)
    tail = parser.add_mutually_exclusive_group()
    tail.add_argument("--return-raw", type=int, default=108)
    tail.add_argument("--hold",action="store_true")
    args = parser.parse_args()
    result = compile_profile(args.folder, delta_m=args.delta_m, peak_speed_delta_mps=args.peak_speed_delta_mps,
                             start_raw=args.start, peak_raw=args.peak,
                             return_raw=None if args.hold else args.return_raw)
    print(json.dumps(result,sort_keys=True))
