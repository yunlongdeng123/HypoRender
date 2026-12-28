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
test ! -e "$J/extend.exit" && test ! -e "$J/extend.pid" || exit 8
echo $$ > "$J/extend.pid"
trap 'echo $? > "$J/extend.exit"' EXIT
while ! test -s "$J/$id.exit"; do
    kill -0 "$(cat "$J/$id.pid")" || { sleep 1; test -s "$J/$id.exit" || exit 3; }
    sleep 4
done
test "$(cat "$J/$id.exit")" = 0
test ! -e "$J/PAUSE_AFTER_STAGE"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
date -u
echo boot_check > "$J/current"
"$P" -Bu extend/driver.py --plan
if ! test -s screen_L05.json;then
    echo frozen_check > "$J/current"
    "$T" -Bu screen.py L05 "$id" > "$J/$id.screen.log" 2>&1 || tail -18 "$J/$id.screen.log"
fi
date -u
echo start_L10 > "$J/current"
"$P" -Bu extend/driver.py low 10000
test -s "$J/score/L10/manifest.json"
date -u
echo GPU_L10_DONE > "$J/current"
