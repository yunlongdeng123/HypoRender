#!/usr/bin/env bash
# Run from any directory. TAG can differ from the numeric checkpoint step.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MALLOC_ARENA_MAX=2
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
"$P" -Bu score.py metrics "$@"
"$T" -Bu score.py road "$@"
"$T" -Bu score.py photo "$@"
echo "SCALE_Z_SCORE_PASS $1"

