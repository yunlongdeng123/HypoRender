#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=2
G=/root/autodl-tmp/_wsjob/s1_d_scale_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
test ! -e /dev/nvidia0
test "$(cat "$G/controller.exit")" = 0
exec 8>"$G/post.lock"
flock -n 8
trap 'echo $? > "$G/post.exit"' EXIT
"$P" -Bu archive.py &
arch=$!
score(){
    local k=$1
    local p="$G/$k"
    if [ ! -s "$p/appearance/metrics.json" ];then "$P" -Bu colors/post.py "$p/appearance"; fi
    if [ ! -s "$p/score_pred/summary.json" ];then "$P" -Bu ../s1_surface_20261226/score.py "$p/job/holdout/pred" "$p/score_pred"; fi
    if [ ! -s "$p/score_color/summary.json" ];then "$P" -Bu ../s1_surface_20261226/score.py "$p/appearance/pred" "$p/score_color"; fi
}
score 10k >>"$G/10k/score.log" 2>&1 &
left=$!
score 15k >>"$G/15k/score.log" 2>&1 &
right=$!
res=0
for p in "$left" "$right" "$arch";do wait "$p" || res=$?;done
test "$res" = 0
"$P" -Bu colors/evaluate_views.py
"$T" -Bu geometry/run.py all
"$P" -Bu summarize_run.py

