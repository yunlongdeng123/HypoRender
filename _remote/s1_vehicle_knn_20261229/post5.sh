#!/bin/bash
# Use only CPU against closed milestones. No touching live files or latest-state pointers.
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_knn_20261229
J=/root/autodl-tmp/_wsjob/s1_vehicle_knn_20261229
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
while ! test -s "$J/run1.exit"; do
    kill -0 "$(cat "$J/run1.pid")" || { sleep 1; test -s "$J/run1.exit" || exit 3; }
    sleep 8
done
test "$(cat "$J/run1.exit")" = 0
test -s "$J/K05/job/complete.json"
test -s "$J/score/K05/manifest.json"
date -u
(
    for tag in test K05;do
        test -s "$J/$tag/archive.json" || "$P" -Bu seal.py "$tag"
        echo 0 > "$J/$tag/seal.cpu.exit"
    done
) >"$J/$attempt.seal.log" 2>&1 & archive=$!
(
    test -s score/records/K05.json || bash score/cpu.sh K05
    echo 0 > "$J/K05/score.cpu.exit"
) >"$J/$attempt.score.log" 2>&1 & scoring=$!
(
    test -s quality_lr.json || "$T" -Bu eval_lr.py K05
    if test -s screen_K05.json; then
        test -s overlap_K05.json || "$T" -Bu overlap.py K05
    fi
) >"$J/$attempt.quality.log" 2>&1 & crops=$!
(
    test -s drift_2000.json || "$T" -Bu drift_lr.py 2000
    test -s drift_5000.json || "$T" -Bu drift_lr.py 5000
) >"$J/$attempt.drift.log" 2>&1 & drift=$!
rc=0
for pid in $crops $drift $archive $scoring; do
    wait "$pid" || rc=1
done
test "$rc" = 0
"$P" -Bu receipt.py test K05
test -s stage_geometry_K05.json || "$P" -Bu stage_geometry.py K05
test -s rescue_road_K05.json || "$P" -Bu rescue_road.py K05
test -s whole_K05.json || "$T" -Bu whole.py K05
test -s scale_trace_5000.json || "$T" -Bu scale_trace.py 5000
test -s overlap_K05.json || "$T" -Bu overlap.py K05
date -u
