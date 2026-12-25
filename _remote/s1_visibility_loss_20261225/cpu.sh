#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export W=/root/autodl-tmp/_wsjob/s1_visibility_loss_20261225/road
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test -e "$W/release.json"
test ! -e /dev/nvidia0
test ! -e "$W/finish.pid"
nohup bash -c '
    "$P" -Bu four.py && "$P" -Bu finish.py road && "$P" -Bu score_pair.py
    rc=$?
    echo "$rc" >"$W/finish.exit"
    exit "$rc"
' </dev/null >"$W/finish.log" 2>&1 &
echo $! >"$W/finish.pid"
echo CPU_STARTED $(cat "$W/finish.pid")
