#!/bin/bash
# CPU only. From the vehicle_depth directory:
# bash run.sh 15000             primary audited capture tables and sparse layer analysis
# bash run.sh 20000 capture     capture-only when only the evaluation is resident
# bash run.sh 25000 layers      recompute capture and add conditional ablations
# Accepted steps 10000,15000,20000,25000,30000,35000 after the corresponding view score has passed.
set -eu -o pipefail
cd "$(dirname "$0")"
case "${1:-}" in 10000|15000|20000|25000|30000|35000) ;; *) exit 2;; esac
case "${2:-layers}" in capture|layers) ;; *) exit 2;; esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=2
unset PYTHONPATH
/root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu audit.py "$1"
if test "${2:-layers}" = layers;then
    /root/autodl-tmp/envs/drivingeditor/bin/python -Bu layers.py "$1"
fi
