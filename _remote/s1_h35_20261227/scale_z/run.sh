#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
J=/root/autodl-tmp/_wsjob/s1_h35_20261227
G=$J/scale_z
mkdir -p "$G"
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES
label=$1
shift
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 4
test ! -e "$G/$label.exit"
trap 'echo $? > "$G/$label.exit"' EXIT
date -u
test "$(cat "$J/coord/z1.exit")" = 0
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$(sed -n '2p' "$J/queue.log")"
test -s "$J/coord/eval/Z05/manifest.json"
"$P" -Bu scale_z/driver_z.py "$@"
date -u

