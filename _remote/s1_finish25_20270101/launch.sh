#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH PYTHONOPTIMIZE
D=/root/autodl-tmp/_wsjob/s1_geometry_20261231/finish25
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
df -B1 -T / "$D"
if [ "$1" = check ];then exec "$P" -IBu finish.py check;fi
test "$1" = run
test "$(cat /proc/sys/kernel/random/boot_id)" = "$2"
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$3"
export EXPECTED_BOOT="$2" ACTUAL_GPU="$3"
test -f "$D/prefix.json"
trap 'echo $? > "$D/queue.exit"' EXIT
"$P" -IBu finish.py run
