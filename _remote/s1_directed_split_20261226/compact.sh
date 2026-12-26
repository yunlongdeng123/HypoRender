#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
W=/root/autodl-tmp/_wsjob/s1_directed_split_20261226
test -e /dev/nvidia0 && test ! -e "$W/probe"
test ! -e "$W/gpu.log"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nohup bash -c '/root/autodl-tmp/envs/drivingeditor/bin/python -Bu compact.py; rc=$?; echo "$rc" >"$1/gpu.exit";exit "$rc"' _ "$W" </dev/null >"$W/gpu.log" 2>&1 &
echo $! > "$W/gpu.pid"
echo STARTED $!
