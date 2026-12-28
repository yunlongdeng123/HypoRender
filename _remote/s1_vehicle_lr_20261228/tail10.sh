#!/bin/bash
# Continue only from an independently verified 5K export. Startup attempts are write-once.
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_lr_20261228
J=/root/autodl-tmp/_wsjob/s1_vehicle_lr_20261228
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset PYTHONPATH CUDA_VISIBLE_DEVICES PYTHONOPTIMIZE S1_INIT_LOCK S1_SUPERVISION
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export S1_BOOT="$1" EXPECTED_BOOT="$1"
id="$2"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$1"
test -s "$J/extend.pid"
echo $$ > "$J/$id.tail.pid"
trap 'echo $? > "$J/$id.tail.exit"' EXIT
while ! test -s "$J/extend.exit"; do
    kill -0 "$(cat "$J/extend.pid")" || { sleep 1; test -s "$J/extend.exit" || exit 3; }
    sleep 4
done
test "$(cat "$J/extend.exit")" = 0
test ! -e "$J/PAUSE_AFTER_STAGE"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
for k in Z10 L10; do
    echo "screen_$k" > "$J/current"
    date -u
    test -s "screen_$k.json" || "$T" -Bu screen10.py "$k" "$id"
done
echo ALL_GPU_DONE > "$J/current"
date -u
