#!/bin/bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
T=$(dirname "$D")
U=$(dirname "$T")/uniad
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$D/cache" XDG_CACHE_HOME="$D/cache" NUMBA_CACHE_DIR="$D/cache"
mkdir -p "$D/cache"
case "$1" in
 cpu) export CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 ONEDNN_PRIMITIVE_CACHE_CAPACITY=0 VAD_CPU_RSS_KIB=2750000 ;;
 cuda) test -c /dev/nvidia0; export CUDA_VISIBLE_DEVICES=0 ;;
 *) exit 2 ;;
esac
case "$2" in
 sd) cd "$T/sparsedrive"; export PYTHONPATH="$PWD/src"
 if [[ $1 == cuda ]]; then
  export PYTHONPATH="$PWD/overlay:$PYTHONPATH" LD_LIBRARY_PATH="$PWD/cuda/lib64:$U/venv/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
 fi ;;
 vad) cd "$T/vad"; export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$PWD/VAD:$PWD" ;;
 uniad) cd "$U/repo"; export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$PWD" ;;
 *) exit 2 ;;
esac
exec "$U/venv/bin/python" -Bu "$D/$3.py" "$1" "$2" "${@:4}"
