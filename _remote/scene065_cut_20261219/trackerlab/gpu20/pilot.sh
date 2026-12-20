#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
for arm in actual nine clean native; do
  date -u; echo "$arm"
  if [ "$arm" != actual ]; then
    [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -gt 6000 ] || exit 7
  fi
  "$PY" -Bu preflight.py --gpu sparsedrive --arm "$arm" > "gpu20/$arm.log" 2>&1
  echo "ok $arm"
done
date -u
