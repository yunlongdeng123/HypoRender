#!/usr/bin/env bash
set -euo pipefail
U="$(cd "$(dirname "$0")" && pwd)"
cd "$U"
mkdir -p tmp mpl cache numba
export MPLCONFIGDIR="$U/mpl" XDG_CACHE_HOME="$U/cache" NUMBA_CACHE_DIR="$U/numba"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$U/tmp" MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$U/cache/cuda"
export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$U/repo"
cd repo
exec "$U/venv/bin/python" -u "$U/track_gate.py"
