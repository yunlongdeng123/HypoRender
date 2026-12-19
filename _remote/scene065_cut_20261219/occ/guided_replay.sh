#!/usr/bin/env bash
set -euo pipefail
O="$(cd "$(dirname "$0")" && pwd)"
U="$(cd "$O/../uniad" && pwd)"
mkdir -p "$O"/{tmp,mpl,cache,numba}
export MPLCONFIGDIR="$O/mpl" XDG_CACHE_HOME="$O/cache" NUMBA_CACHE_DIR="$O/numba"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$O/tmp" MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$O/cache/cuda"
export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$U/repo"
cd "$U/repo"
exec "$U/venv/bin/python" -u "$O/guided_replay.py" "$@"
