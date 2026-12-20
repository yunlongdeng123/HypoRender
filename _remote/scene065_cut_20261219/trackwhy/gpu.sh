#!/usr/bin/env bash
# Each invocation runs one diagnostic phase and exits. No automatic launch.
set -euo pipefail
case "${1:-}" in exact|gate|pixels|cases) ;; *) echo "Choose exact, gate, pixels or cases" >&2; exit 2;; esac
D="$(cd "$(dirname "$0")" && pwd)"
U="$(cd "$D/../uniad" && pwd)"
[[ -s "$D/preflight.json" ]] || { echo "Missing CPU preflight"; exit 2; }
test -c /dev/nvidia0 || { echo "No GPU device"; exit 3; }
free=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
((free>=5632)) || { echo "Need 5632 MiB free"; exit 4; }
mkdir -p "$D"/{tmp,mpl,cache,numba}
export CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR="$D/mpl" XDG_CACHE_HOME="$D/cache" NUMBA_CACHE_DIR="$D/numba"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$D/tmp" MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_PATH="$D/cache/cuda"
export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$U/repo"
cd "$U/repo"
exec "$U/venv/bin/python" -Bu "$D/probe.py" --gpu "$1"
