#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export U=$PWD/../../uniad V=$PWD/../sparsedrive
export PYTHONPATH="$V:$V/src"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-gpu}" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=''
else
    [[ -c /dev/nvidia0 ]] || { echo 'No GPU attached' >&2; exit 2; }
    export PYTHONPATH="$V/overlay:$PYTHONPATH"
    export LD_LIBRARY_PATH="$V/cuda/lib64:$U/venv/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
fi
exec "$U/venv/bin/python" -Bu serve_sparse.py "${1:-gpu}"
