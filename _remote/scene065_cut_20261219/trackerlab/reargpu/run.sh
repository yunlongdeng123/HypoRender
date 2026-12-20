#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
R="$PWD/reargpu"
mkdir -p "$R"/{tmp,mpl,cache,numba}
export CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR="$R/mpl" XDG_CACHE_HOME="$R/cache" NUMBA_CACHE_DIR="$R/numba"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$R/tmp" MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$R/cache/cuda"
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
nvidia-smi --id=0 --query-gpu=uuid,memory.total,memory.free --format=csv
"$PY" -Bu reargpu/launch.py --gpu uniad "$@"
