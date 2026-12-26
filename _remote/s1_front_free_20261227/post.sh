#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
G=/root/autodl-tmp/_wsjob/s1_front_free_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
test ! -e /dev/nvidia0
test "$(cat "$G/controller.exit")" = 0
exec 8>"$G/post.lock"
flock -n 8
trap 'echo $? > "$G/post.exit"' EXIT
"$P" -Bu archive.py &
arch=$!
ok=0
"$P" -Bu photometry/run.py F10 >"$G/photo.log" 2>&1 || ok=1
if [ "$ok" = 0 ];then "$T" -Bu metrics/run.py F10 >"$G/metrics.log" 2>&1 || ok=1;fi
wait "$arch" || ok=1
test "$ok" = 0
echo "F10 post complete"
