#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_nearfield_20261227
O=/root/autodl-tmp/_wsjob/s1_nearfield_20261227
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset CUDA_VISIBLE_DEVICES PYTHONPATH
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
test -e /dev/nvidia0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(df -P /root | tail -1 | awk '{print $4}')" -gt 7000000
exec 9>/root/autodl-tmp/_wsjob/scene065_cut_20261219/fullq/.gpu_slot.lock
flock -n 9
trap 'echo $? > "$O/queue.exit"' EXIT
date -u
cat /proc/sys/kernel/random/boot_id
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader
"$T" -Bu control/protocol.py
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
sync
echo OK
