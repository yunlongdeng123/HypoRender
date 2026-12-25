#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
T=/root/autodl-tmp/envs/drivingeditor/bin/python
W=/root/autodl-tmp/_wsjob/s1_visibility_loss_20261225/road
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test ! -e "$W/job"
test ! -e "$W/worker.exit"
test -e /dev/nvidia0
test "$(cat /proc/sys/kernel/random/boot_id)" != "e5968193-4f9a-4c4b-94a3-f59e59b85d73"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(df -B1 --output=avail "$W" | tail -1)" -gt 6800000000
nohup bash -c '"$1" -Bu stage_space.py road; rc=$?; echo "$rc" >"$2/worker.exit"; exit "$rc"' _ "$T" "$W" </dev/null >"$W/worker.log" 2>&1 &
echo $! >"$W/worker.pid"
echo STARTED $(cat "$W/worker.pid")
