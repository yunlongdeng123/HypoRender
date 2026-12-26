#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=2
G=/root/autodl-tmp/_wsjob/s1_surface_20261226
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
test ! -e /dev/nvidia0
test "$(cat "$G/queue.exit")" = 0
exec 8>"$G/cpu.lock"
flock -n 8
trap 'echo $? > "$G/cpu.exit"' EXIT
run(){
 local arm="$1";local base="$G/$arm"
 date -u;echo start "$arm"
 if [ "$arm" != B ];then
    if [ ! -s "$base/result.json" ]; then "$P" -Bu finish.py "$arm" ;fi
 fi
 "$P" -Bu evaluate_road.py check "$arm"
 if [ ! -s "$base/appearance/metrics.json" ]; then "$P" -Bu appearance/post.py "$base/appearance";fi
 if [ ! -s "$base/score_color/summary.json" ];then "$P" -Bu score.py "$base/appearance/pred" "$base/score_color";fi
 date -u;echo complete "$arm"
}
for arm in D B C E;do
 run "$arm" >>"$G/$arm/post.log" 2>&1 &
 pid=$!;echo "$arm" "$pid"
 if [[ $arm == D || $arm == C ]];then p=$pid;else
     res=0;wait "$p" || res=$?
     wait "$pid" || res=$?
     test "$res" = 0
 fi
done
"$P" -Bu evaluate_road.py all
"$P" -Bu evaluate_views.py
"$P" -Bu deletion.py
"$P" -Bu crossroad.py
"$P" -Bu package.py

