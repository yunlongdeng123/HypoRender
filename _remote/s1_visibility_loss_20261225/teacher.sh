#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
Z=/root/autodl-tmp/_wsjob/s1_visibility_loss_20261225
Q=$Z/road/query
O=$Z/vc01
test "$(cat "$Z/road/worker.exit")" = 0
test -e "$Q/manifest.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$O"
echo VC_START
"$T" -Bu teacher/viewcrafter/run.py --input "$Q/teacher" --output "$O/output" --steps 50 --seed 123 >"$O/run.log" 2>&1
echo VC_FINISHED
"$P" -Bu teacher/preview.py "$Q" "$O"
echo PREVIEW_READY
"$T" -Bu dry_gradient.py "$O" "$Q" >"$O/grad.log" 2>&1
echo GRADIENT_DONE
