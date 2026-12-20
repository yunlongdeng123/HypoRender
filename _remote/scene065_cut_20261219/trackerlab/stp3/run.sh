#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536 MALLOC_MMAP_THRESHOLD_=131072
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=32
export PY=/root/autodl-tmp/envs/hyporender-cpu/bin/python
device=${1:-cpu}
if [[ $device = cpu ]]; then export CUDA_VISIBLE_DEVICES=''; fi
if [[ $# -gt 0 ]]; then shift; fi
"$PY" -W ignore::SyntaxWarning -u run.py --device "$device" "$@"
