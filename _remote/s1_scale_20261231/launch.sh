#!/usr/bin/env bash
# bash launch.sh check | run <boot UUID> <GPU UUID> <absolute decision file> | status
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH PYTHONOPTIMIZE
N=/root/autodl-tmp/_wsjob/s1_geometry_20261231
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
df -B1 -T / "$N"
case "${1-}" in
    check|status) test "$#" = 1 ;;
    run)
        test "$#" = 4
        export EXPECTED_BOOT="$2" ACTUAL_GPU="$3"
        test "$2" = "$(cat /proc/sys/kernel/random/boot_id)"
        test "$3" = "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
        test "$4" = "$N/probe_v3/decision.json"
        ;;
    *) exit 2 ;;
esac
exec "$P" -IBu scale.py "$@"
