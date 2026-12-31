#!/bin/bash
# Run on the no-GPU instance only, after both checkpoints have been cold-rendered.
set -euo pipefail
cd "$(dirname "$0")"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=''
export N=/root/autodl-tmp/_wsjob/s1_geometry_20261231
export P=/root/autodl-tmp/envs/hyporender-cpu/bin/python T=/root/autodl-tmp/envs/drivingeditor/bin/python
test -f "$N/PAUSE_AFTER_STAGE"
test ! -c /dev/nvidia0
check_space() {
    date -u
    df -B1 -T / "$N"
    test "$(df -B1 --output=avail "$N"|tail -1)" -gt 11000000000
}
check_space
case "$1" in
  score)
    mkdir -p "$N/score"
    pids=()
    for i in 0 1 2 3 4; do
        taskset -c "$i" "$T" -IBu score_range.py "$((4*i))" "$((4*(i+1)))" >"$N/part$i.log" 2>&1 &
        pids+=($!)
    done
    fail=0
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    test "$fail" = 0
    check_space
    "$T" -IBu score_scan.py
    "$T" -IBu score_scan.py --verify
    "$T" -IBu samples.py
    ;;
  core)
    "$P" -IBu review.py
    "$P" -IBu road_eval.py
    "$P" -IBu post_pose.py --write
    check_space
    "$P" -IBu review.py --verify
    "$P" -IBu road_eval.py --verify
    "$P" -IBu post_pose.py --verify
    ;;
  edit)
    "$T" -IBu editgeo_blend.py
    "$T" -IBu editgeo_score.py
    "$T" -IBu editgeo_blend_score.py
    check_space
    for tag in S10 G10;do "$T" -IBu editgeo_export.py "$tag" --verify;done
    for file in editgeo_blend editgeo_score editgeo_blend_score;do "$T" -IBu "$file.py" --verify;done
    ;;
  *) exit 2 ;;
esac
check_space
