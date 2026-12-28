#!/bin/bash
# One read-only follow-up per new attempt. Wait for P05's physical export.
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_density_20261228
J=/root/autodl-tmp/_wsjob/s1_vehicle_density_20261228
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export EXPECTED_BOOT="$1"
attempt="$2"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$EXPECTED_BOOT"
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$3"
test ! -e "$J/$attempt.exit" && test ! -e "$J/screen/$attempt" || exit 12
echo $$ > "$J/$attempt.pid"
trap 'echo $? > "$J/$attempt.exit"' EXIT
date -u
while ! test -s "$J/run1.exit"; do
    kill -0 "$(cat "$J/run1.pid")" || exit 4
    sleep 5
done
test "$(cat "$J/run1.exit")" = 0
test -s "$J/score/P05/manifest.json"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(cat "$J/current")" = GPU_DONE
for n in {1..20};do
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && break
    sleep 2
done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for tag in A P05;do
    date -u
    if ! test -f "screen_$tag.json"; then
        "$T" -Bu screen.py "$tag" "$attempt"
    fi
done
date -u
