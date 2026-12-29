#!/bin/bash
set -euo pipefail
umask 077
B=/root/HypoRender/_remote/s1_vehicle_joint_20261229
J=/root/autodl-tmp/_wsjob/s1_vehicle_joint_20261229
D=$B/recovery_q10; Y=$J/recovery_q10
V=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
cd "$B"
unset PYTHONPATH PYTHONOPTIMIZE
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2 PYTHONNOUSERSITE=1
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(df -B1 --output=avail "$J"|tail -1)" -gt 10000000000
test "$#" -gt 0
exec 9>>"$Y/recovery.lock"
flock -n 9
for t in "$@"; do 
  echo "$(date -Is) $t"
  case "$t" in 
   audit) "$V" -Bu "$D/audit.py";;
   stage_geometry|rescue_road) "$V" -Bu "$D/score.py" "$t";;
   eval_lr|whole|overlap) "$T" -Bu "$D/score.py" "$t";;
   finalize) "$V" -Bu "$D/finalize.py";;
   *) exit 2;;
  esac
done
echo "$(date -Is) DONE"

