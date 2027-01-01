#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONOPTIMIZE
T=/root/autodl-tmp/envs/drivingeditor/bin/python
D=/root/autodl-tmp/_wsjob/s1_geometry_20261231/joint01
export EXPECTED_BOOT=$(cat /proc/sys/kernel/random/boot_id)
export ACTUAL_GPU=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ "$ACTUAL_GPU" == GPU-* && "$ACTUAL_GPU" != *$'\n'* ]]
test -s "$D/plan.json"
exec 9>"$D/queue.lock"
flock -n 9
for step in "$@";do
  case "$step" in
    shape-smoke|center-smoke|center-replay|shape-replay|shape-render|center-render) ;;
    *) exit 2 ;;
  esac
  arm=${step%-*}
  job=${step#*-}
  log="$D/$step-$(date +%s).log"
  date -u
  df -B1 -T / "$D"
  echo "START $step $log"
  CUDA_VISIBLE_DEVICES=0 "$T" -IBu run.py "$arm" "$job" >"$log" 2>&1 || { tail -30 "$log"; exit 1; }
  tail -1 "$log"
  echo "PASS $step"
done
df -B1 -T / "$D"
date -u
