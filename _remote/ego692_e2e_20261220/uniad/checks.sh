#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
(
    flock 9
    "$(cat python.txt)" -B test_attention.py > attention.json
    "$(cat python.txt)" -B preflight.py
) 9>/tmp/ego692_model_load.lock
