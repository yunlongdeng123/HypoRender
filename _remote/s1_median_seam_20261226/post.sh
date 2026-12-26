#!/bin/bash
# Run once, after GPU release. Keep all model files on the instance or verified cloud mount.
set -euo pipefail
cd "$(dirname "$0")"
V=/root/autodl-tmp/_wsjob/s1_median_seam_20261226
D="$V/road"
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
test ! -e /dev/nvidia0
test -s "$D/release.json"
test "$(cat "$D/worker.exit")" = 0
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
trap 'echo $? > "$D/finish.exit"' EXIT
"$P" -Bu finish.py road &
archive_pid=$!
"$P" -Bu four.py > "$D/four.log" 2>&1
echo "actor checks finished"
"$P" -Bu support_pair.py > "$D/support.log" 2>&1
echo "support checks finished"
"$P" -Bu seam/seam.py --other "$D/job/holdout" --out records/seam_depth.json > "$D/seam.log" 2>&1
echo "seam checks finished"
wait "$archive_pid"
"$P" -Bu compare_scored.py median
"$P" -Bu compare_omni.py --median
"$P" -Bu summarize_depth.py
echo "postprocessing finished"
