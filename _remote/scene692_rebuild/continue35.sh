#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/_wsjob/scene692_rebuild
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
exec 7>runs/lock
flock -n 7
[[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader) == GPU-* ]]
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
[[ "$free" =~ ^[0-9]+$ ]] && (( free >= 4500 ))
ssd=$(df -B1 --output=avail . | tail -1)
(( ssd >= 8000000000 ))
exec /root/autodl-tmp/envs/drivingeditor/bin/python -Bu continue35.py --execute
