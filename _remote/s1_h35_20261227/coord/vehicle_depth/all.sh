#!/bin/bash
# Full per-stage CPU diagnostic. Requires the completed view score and both local checkpoints.
# Usage: bash all.sh 15000
set -eu -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=2
unset PYTHONPATH
bash run.sh "$1" layers
/root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu confidence.py "$1"
/root/autodl-tmp/envs/drivingeditor/bin/python -Bu pose.py "$1"
