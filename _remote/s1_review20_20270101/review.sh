#!/usr/bin/env bash
# Run only after the read-only render and seal20.py.
set -eu
cd "$(dirname "$0")"
export N=/root/autodl-tmp/_wsjob/s1_geometry_20261231
export R="$N/review20"
export T=/root/autodl-tmp/envs/drivingeditor/bin/python P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
test -e "$N/scale25/PAUSE_AFTER_STAGE"
test -f "$R/done.json"
test ! -e /dev/nvidia0
df -B1 -T / "$N"
test "$(df -B1 --output=avail "$N"|tail -1)" -gt 11000000000
case "$1" in
    metrics)
        "$T" -IBu accept.py --run --jobs 4
        "$T" -IBu accept.py --verify ;;
    samples)
        "$T" -IBu details20.py ;;
    optics)
        "$P" -IBu geometry20.py ;;
    *) exit 2 ;;
esac
