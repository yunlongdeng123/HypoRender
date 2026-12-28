#!/bin/bash
# One read-only follow-up per new attempt. Wait for S3's physical export.
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_supervision_20261228
J=/root/autodl-tmp/_wsjob/s1_vehicle_supervision_20261228
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export EXPECTED_BOOT="$1"
attempt="$2"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$EXPECTED_BOOT"
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$3"
test ! -e "$J/$attempt.exit" && test ! -e "$J/probe/$attempt" || exit 12
echo $$ > "$J/$attempt.pid"
trap 'echo $? > "$J/$attempt.exit"' EXIT
date -u
while ! test -s "$J/score/S3/manifest.json" || ! grep -q 'VERIFIED S3' "$J/run2.log";do
    test ! -s "$J/run2.exit" && kill -0 "$(cat "$J/run2.pid")" || exit 4
    sleep 4
done
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(cat "$J/current")" = GPU_DONE
for n in {1..20};do
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && break
    sleep 2
done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e gradients.json
date -u
"$T" -Bu gradient_probe.py "$attempt"
date -u
