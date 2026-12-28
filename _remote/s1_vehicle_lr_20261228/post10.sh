#!/bin/bash
# Use only CPU against closed milestones. No touching live files or latest-state pointers.
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_lr_20261228
J=/root/autodl-tmp/_wsjob/s1_vehicle_lr_20261228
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
test -s "$J/score/L10/manifest.json"
test -s "$J/scale_z/10000/receipt.json"
date -u
"$P" -Bu extend/driver.py --verify 10000
(
    if ! test -s "$J/scale_z/10000/archive.json";then
        "$P" -Bu extend/driver.py --archive low 10000
    fi
) > "$J/$attempt.archive.log" 2>&1 & archive=$!
(
    test -s stage_geometry_L05.json || "$P" -Bu stage_geometry.py L05
    test -s stage_geometry_L10.json || "$P" -Bu stage_geometry.py L10
    test -s rescue_road_L10.json || "$P" -Bu rescue_road.py L10
    test -s quality_lr_L10.json || "$T" -Bu eval_lr.py L10
    test -s whole_L10.json || "$T" -Bu whole.py L10
    test -s usage_10000.json || "$T" -Bu usage.py
    test -s scale_trace_10000.json || "$T" -Bu scale_trace.py 10000
    test -s overlap_L10.json || "$T" -Bu overlap.py L10
) > "$J/$attempt.scores.log" 2>&1 & scores=$!
rc=0
wait "$scores" || rc=1
wait "$archive" || rc=1
test "$rc" = 0
"$P" -Bu finish.py
date -u
