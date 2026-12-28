#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
O=/root/autodl-tmp/_wsjob/s1_h35_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
tag=$1
test -s "$O/eval/$tag/manifest.json"
trap 'echo $? > "$O/analysis_$tag.exit"' EXIT
"$P" -Bu eval/metrics.py "$tag"
if [[ "$tag" != replay ]];then
 "$T" -Bu eval/road.py "$tag"
fi
"$T" -Bu eval/photo.py "$tag"
date -u
