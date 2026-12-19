#!/usr/bin/env bash
set -euo pipefail
J=$(cd -- "$(dirname -- "$0")" && pwd)
source /root/autodl-tmp/_wsjob/simagent_20261218/youyun_cpu/boot.sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$J/tmp" MPLCONFIGDIR="$J/tmp/mpl" XDG_CACHE_HOME="$J/tmp/cache" HOME="$J/tmp"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
exec python -Bu "$J/server.py" "$@"
