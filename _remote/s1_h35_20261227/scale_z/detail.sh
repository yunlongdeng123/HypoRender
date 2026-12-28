#!/bin/bash
# Score the same held-out rays as the two 15K runs. CPU only.
set -eu
cd /root/HypoRender/_remote/s1_h35_20261227
J=/root/autodl-tmp/_wsjob/s1_h35_20261227
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
for n in "$@";do
 case "$n" in 20000|25000|30000|35000) ;;*)exit 2;;esac
 dest=$J/scale_z/$n
 test -s "$dest/post.json"
 date -u
 "$P" -Bu coord/coverage/coverage.py "$n"
 bash coord/vehicle_depth/all.sh "$n"
 "$T" -Bu coord/guard/origin67.py "$n"
 date -u
 echo 0 >"$dest/detail.exit"
done
