#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
G=/root/autodl-tmp/_wsjob/s1_front_free_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset CUDA_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2
if [ "${1:-}" = child ];then
    trap 'echo $? > "$G/controller.exit"' EXIT
    "$P" -Bu launch.py
else
    test -e /dev/nvidia0
    test ! -e "$G/controller.pid"
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
    nohup bash start.sh child >"$G/controller.log" 2>&1 </dev/null &
    echo "$!" > "$G/controller.pid"
    echo STARTED $!
fi
