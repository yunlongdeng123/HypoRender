#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
O=/root/autodl-tmp/_wsjob/s1_h35_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset CUDA_VISIBLE_DEVICES PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test -e /dev/nvidia0
test "$(cat /proc/sys/kernel/random/boot_id)" = "$(sed -n '2p' "$O/queue.log")"
case "$1" in
 replay)
  while ! test -s "$O/queue.exit";do
    kill -0 "$(cat "$O/queue.pid")" || exit 12
    sleep 5
  done
  test "$(cat "$O/queue.exit")" = 0
  test -s "$O/scale/smoke_passed.json"
  ;;
 20000|25000|30000|35000)
  test -s "$O/eval/replay/manifest.json"
  test ! -e "$O/scale/$1"
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  "$P" -Bu scale/continue35.py gpu "$1"
  ;;
 *) exit 9;;
esac
date -u
"$T" -Bu eval/capture.py "$1" --base "$O/scale"
test -s "$O/eval/$1/manifest.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
date -u
echo PASS_STAGE "$1"
