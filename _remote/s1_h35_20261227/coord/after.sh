#!/bin/bash
# Run the independent coordinate arm only after the H20 and I05 capture gates.
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
J=/root/autodl-tmp/_wsjob/s1_h35_20261227
G="$J/coord"
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset CUDA_VISIBLE_DEVICES PYTHONPATH PYTHONOPTIMIZE S1_INIT_LOCK
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
tag=$1
exp=$2
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] && [[ "$exp" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 4
test ! -e "$G/$tag.exit"
trap 'echo $? > "$G/$tag.exit"' EXIT
date -u
while ! test -s "$J/initial_$exp.exit";do
 kill -0 "$(cat "$J/initial_$exp.pid")" || exit 7
 sleep 8
done
test "$(cat "$J/initial_$exp.exit")" = 0
test -s "$J/init_eval/I05/manifest.json"
test -s "$G/trials/ready.json"
test ! -e "$G/trials/$tag"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$(sed -n '2p' "$J/queue.log")"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(df -B1 --output=avail "$J" | tail -1)" -gt 10500000000
export S1_INIT_ACTION=all
date -u
"$P" -Bu coord/run_coord.py all "$tag"
test -s "$G/trials/$tag/job/complete.json"
date -u
"$T" -Bu coord/readout_coord.py collect "$tag" > "$G/${tag}_capture.log" 2>&1
test -s "$G/eval/Z05/manifest.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
date -u

