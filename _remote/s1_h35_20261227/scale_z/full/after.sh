#!/bin/bash
# Bind the small-canvas extension to the verified final state, then release the slot.
set -eu
cd /root/HypoRender/_remote/s1_h35_20261227
J=/root/autodl-tmp/_wsjob/s1_h35_20261227
S=$J/scale_z
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
label=$1
parent=$2
test ! -e "$S/$label.exit"
trap 'echo $? >"$S/$label.exit"' EXIT
while ! test -s "$S/$parent.exit";do kill -0 "$(cat "$S/$parent.pid")" || exit 8; sleep 5;done
test "$(cat "$S/$parent.exit")" = 0
test -s "$S/35000/receipt.json"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$(sed -n '2p' "$J/queue.log")"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
date -u
"$T" -Bu scale_z/full/export_legacy.py render
test -s "$S/full/manifest.json"
date -u
