#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
if [[ "${1:-}" == gpu ]]; then
  export PYTHONPATH="$PWD/overlay:$PYTHONPATH"
  export LD_LIBRARY_PATH="$PWD/cuda/lib64:$PWD/../../uniad/venv/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
  [[ -c /dev/nvidia0 ]] || { echo 'GPU is not attached' >&2; exit 2; }
else
  export CUDA_VISIBLE_DEVICES=''
fi
exec "$PWD/../../uniad/venv/bin/python" -u "$PWD/adapter.py" "$@"
