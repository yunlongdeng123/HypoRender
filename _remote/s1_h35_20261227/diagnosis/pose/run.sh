#!/bin/bash
# Run after a completed scale_z/views metrics score. CPU only, no cache/optimization.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in 20000|25000|30000|35000) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
unset PYTHONPATH
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
"$P" -Bu observations.py
"$P" -Bu training.py "$1"
"$P" -Bu recenter.py "$1"
"$T" -Bu sparse.py "$1"
"$T" -Bu common.py "$1"
