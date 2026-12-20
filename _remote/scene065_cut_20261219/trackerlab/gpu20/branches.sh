#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export V=$PWD/sparsedrive U=$PWD/../uniad
export DRIVER_PYTHONPATH="${PYTHONPATH:-}" DRIVER_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$V:$V/src:$V/overlay" LD_LIBRARY_PATH="$V/cuda/lib64:$U/venv/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0
test -c /dev/nvidia0
[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 17000 ]
exec "$U/venv/bin/python" -Bu gpu20/branches.py "$@"
