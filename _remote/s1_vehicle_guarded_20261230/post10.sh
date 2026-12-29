#!/bin/bash
# Use only CPU against closed milestones. No touching live files or latest-state pointers.
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_guarded_20261230
J=/root/autodl-tmp/_wsjob/s1_vehicle_guarded_20261230
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
attempt="$1"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test ! -e "$J/$attempt.exit"
exec 8>"$J/cpu.lock"
flock -n 8
echo $$ > "$J/$attempt.pid"
trap 'echo $? > "$J/$attempt.exit"' EXIT
test "$(cat "$J/extend.exit")" = 0
test -s "$J/score/V10/manifest.json"
test -s "$J/scale_z/10000/receipt.json"
date -u
"$P" -Bu extend/driver.py --verify 10000
(
    if ! test -s "$J/scale_z/10000/archive.json";then
        "$P" -Bu extend/driver.py --archive low 10000
    fi
) > "$J/$attempt.archive.log" 2>&1 & archive=$!
(
    test -s stage_geometry_V05.json || "$P" -Bu stage_geometry.py V05
    test -s stage_geometry_V10.json || "$P" -Bu stage_geometry.py V10
    test -s rescue_road_V10.json || "$P" -Bu rescue_road.py V10
    test -s quality_lr_V10.json || "$T" -Bu eval_lr.py V10
    test -s whole_V10.json || "$T" -Bu whole.py V10
    test -s overlap_V10.json || "$T" -Bu overlap.py V10
) > "$J/$attempt.scores.log" 2>&1 & scores=$!
rc=0
wait "$scores" || rc=1
wait "$archive" || rc=1
test "$rc" = 0
"$P" -Bu finish.py
date -u
