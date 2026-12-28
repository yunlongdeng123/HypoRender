#!/bin/bash
# No model loading, no checkpoint transfer. Safe to call once the branch capture is complete.
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_supervision_20261228/score
X=/root/autodl-tmp/_wsjob/s1_vehicle_supervision_20261228/score
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
unset PYTHONPATH PYTHONOPTIMIZE
tag=$1
case "$tag" in A|F1|F2|S1|S2|S3) ;; *) exit 64 ;; esac
mkdir -p "$X"
exec 9>"$X/cpu.$tag.lock"
flock -n 9
date -u
"$P" -Bu bridge.py verify "$tag"
# A completed stage is written atomically. Preserve it on retries. The final
# reducer validates both methods' manifests, checkpoint IDs and physical views.
dest="$X/records/$tag"
test -s "$dest/metrics.json" || "$P" -Bu bridge.py metrics "$tag"
test -s "$dest/road.json" || "$T" -Bu bridge.py road5 "$tag"
test -s "$dest/dual.json" || "$P" -Bu dual.py "$tag"
test -s "$dest/photo.json" || "$T" -Bu bridge.py photo "$tag"
"$P" -Bu summary.py "$tag"
sha256sum "records/$tag.json"
date -u

