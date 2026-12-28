#!/usr/bin/env bash
# Usage: bash init_eval/score.sh [score|check] [--d05 path] [--i05 path] [--out results]
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
if (( $# == 0 )); then set -- score; fi
"$P" -Bu init_eval/metrics.py "$@"
"$T" -Bu init_eval/road5.py "$@"
"$T" -Bu init_eval/photo.py "$@"
echo INIT_EVAL_DONE

