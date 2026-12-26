#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2
G=/root/autodl-tmp/_wsjob/s1_surface_20261226
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test -e /dev/nvidia0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(df -B1 --output=avail "$G" | tail -1)" -gt 9000000000
test ! -e "$G/queue.pid"
"$P" -B -c 'from isolate import *;q=read(A/"records/preflight.json");assert q["seals"]=={n:verify(n) for n in "DCE"} and q["boot"]!=Path("/proc/sys/kernel/random/boot_id").read_text().strip()'
nohup bash queue.sh > "$G/queue.log" 2>&1 </dev/null &
echo $! > "$G/queue.pid"
echo STARTED $!
