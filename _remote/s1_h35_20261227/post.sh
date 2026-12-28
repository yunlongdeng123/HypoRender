#!/bin/bash
# Run after a successful arm stage. All postprocessing is CPU-only.
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
J=/root/autodl-tmp/_wsjob/s1_h35_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
tag=$1
case "$tag" in 20000|25000|30000|35000) ;; *)exit 9;; esac
test "$(cat "$J/$tag.exit")" = 0
test -s "$J/eval/$tag/manifest.json"
trap 'echo $? > "$J/post_$tag.exit"' EXIT
date -u
if ! test -s "$J/scale/$tag/archive.json";then
  "$P" -Bu archive.py "$tag" > "$J/archive_$tag.log" 2>&1 &
  arch=$!
fi
if ! test -s "$J/analysis_$tag.exit" || test "$(cat "$J/analysis_$tag.exit")" != 0;then
  bash analysis.sh "$tag" > "$J/analysis_$tag.log" 2>&1 &
  score=$!
fi
"$T" -Bu family.py "H${tag:0:2}=$J/scale/$tag/run/complete_0$tag.pt"
if test -n "${score-}";then wait "$score";fi
"$P" -Bu cases.py "$tag"
if test -n "${arch-}";then wait "$arch";fi
test -s "$J/scale/$tag/archive.json"
test "$(cat "$J/analysis_$tag.exit")" = 0
test -s "cases/$tag.json"
date -u

