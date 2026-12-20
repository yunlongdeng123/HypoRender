#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
flock /tmp/ego692_model_load.lock "$(cat uniad/python.txt)" -B -u policy.py uniad "$@"
