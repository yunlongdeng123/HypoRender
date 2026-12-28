#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
O=/root/autodl-tmp/_wsjob/s1_h35_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset CUDA_VISIBLE_DEVICES PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2
test -e /dev/nvidia0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(df -P /root | tail -1 | awk '{print $4}')" -gt 22000000
test "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)" -ge 23500
mem=$(cat /sys/fs/cgroup/memory.max)
test "$mem" = max || test "$mem" -ge 30000000000
date -u
cat /proc/sys/kernel/random/boot_id
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader
if [[ "$1" = smoke ]]; then
  trap 'echo $? > "$O/queue.exit"' EXIT
  "$P" -Bu scale/continue35.py gpu smoke
  test -s "$O/scale/smoke_passed.json"
  sync
  echo COLD_REPLAY_OK
fi

