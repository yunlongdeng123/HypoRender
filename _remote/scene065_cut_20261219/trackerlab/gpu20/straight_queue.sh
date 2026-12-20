#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0
# Separate process to avoid overlapping large render, video diffusion and policy allocations.
if [ -n "${1:-}" ]; then
  [[ "$1" =~ ^[0-9]+$ ]]
  for _ in $(seq 1 540); do
    if ! kill -0 "$1" 2>/dev/null; then break; fi
    sleep 2
  done
fi
date -u
test -c /dev/nvidia0
[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 12000 ]
test ! -e ../work/sd_straight_1
../uniad/venv/bin/python -Bu gpu20/straight.py sd_straight_1 --end 115 --levels base,L1
../uniad/venv/bin/python -Bu gpu20/straight.py export sd_straight_1/base sd_straight_1/L1
date -u
echo "VERIFIED"
