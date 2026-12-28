#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
G=/root/autodl-tmp/_wsjob/s1_h35_20261227/coord
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
unset PYTHONPATH
tag=$1
test "$(cat "$G/$tag.exit")" = 0
trap 'echo $? > "$G/post_$tag.exit"' EXIT
date -u
"$P" -Bu coord/readout_coord.py metrics
"$T" -Bu coord/readout_coord.py road5
"$T" -Bu coord/readout_coord.py photo
"$T" -Bu coord/probe.py "$tag"
"$P" -Bu cases_coord.py Z05
"$P" -Bu coord/dual_reference.py
date -u

