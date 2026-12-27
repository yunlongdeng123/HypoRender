#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
G=/root/autodl-tmp/_wsjob/s1_d_hires_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
test ! -e /dev/nvidia0
test "$(cat "$G/controller.exit")" = 0
if [ "${1:-}" != child ];then
    test ! -e "$G/post.pid"
    nohup bash post.sh child >"$G/post.log" 2>&1 </dev/null &
    echo "$!" >"$G/post.pid"
    echo STARTED "$!"
    exit
fi
exec 8>"$G/post.lock"
flock -n 8
trap 'echo $? > "$G/post.exit"' EXIT
"$P" -Bu archive.py >"$G/archive.log" 2>&1 &
a=$!
("$T" -Bu native_eval.py score 15 && "$P" -Bu depth_score.py score) >"$G/hi.log" 2>&1 &
hi=$!
ok=0
"$P" -Bu photometry/run.py H15 >"$G/photo.log" 2>&1 || ok=1
wait "$hi" || ok=1
if [ -e "$G/15k/appearance/supported.npz" ]; then
    "$T" -Bu hires_color.py >"$G/hi_color.log" 2>&1 &
    hc=$!
    "$T" -Bu metrics/run.py H15 >"$G/metrics.log" 2>&1 || ok=1
    wait "$hc" || ok=1
fi
wait "$a" || ok=1
test "$ok" = 0
echo "paired post complete"
