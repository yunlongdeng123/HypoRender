#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
U="$(cd ../../uniad && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/scratch" NUMBA_CACHE_DIR="$PWD/scratch" XDG_CACHE_HOME="$PWD/scratch"
export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$PWD/VAD:$PWD"
mkdir -p scratch
PY="$U/venv/bin/python"
case "${1:-}" in
cpu)
    export CUDA_VISIBLE_DEVICES=""
    "$PY" -Bu views.py
    "$PY" -Bu bridge.py cpu
    ;;
cpu-probe|cpu-replay)
    export CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=131072
    export MALLOC_TRIM_THRESHOLD_=131072 ONEDNN_PRIMITIVE_CACHE_CAPACITY=0
    exec "$PY" -Bu bridge.py "$1" "${2:-actual}"
    ;;
gpu)
    test -c /dev/nvidia0 || { echo "No GPU attached" >&2; exit 1; }
    exec "$PY" -Bu bridge.py gpu "${2:-actual}"
    ;;
*)
    echo "Usage: bash run.sh cpu | cpu-probe actual | cpu-replay | gpu {actual|native|clean|nine}" >&2
    exit 2
    ;;
esac
