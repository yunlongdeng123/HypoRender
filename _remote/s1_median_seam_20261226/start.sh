#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2
T=/root/autodl-tmp/envs/drivingeditor/bin/python
V=/root/autodl-tmp/_wsjob/s1_median_seam_20261226
D="$V/road"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test ! -e "$D/job"
test ! -e "$D/worker.pid"
test -e /dev/nvidia0
test "$(cat /proc/sys/kernel/random/boot_id)" != "bb9b8f14-dfa6-4519-acd7-c9f20e564db6"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(df -B1 --output=avail "$V" | tail -1)" -gt 10500000000
test "$(sha256sum "$D/build.json"|cut -d' ' -f1)" = 92490e2697e92bba6d4d2acf946434fefe3e44e64b945531eff533f2d9562e53
nohup bash -c '
    "$1" -Bu native.py >"$2/native.log" 2>&1
    rc=$?; echo "$rc" >"$2/native.exit"
    if [ "$rc" != 0 ]; then exit "$rc"; fi
    "$1" -Bu stage_space.py road
    rc=$?;echo "$rc" >"$2/road/worker.exit";exit "$rc"
' _ "$T" "$V" </dev/null >"$D/worker.log" 2>&1 &
echo $! >"$D/worker.pid"
echo STARTED $!
