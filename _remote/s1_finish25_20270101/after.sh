#!/usr/bin/env bash
# Start the existing edit evaluation as soon as the training queue exits cleanly.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE PYTHONPATH
D=/root/autodl-tmp/_wsjob/s1_geometry_20261231/finish25
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export EXPECTED_BOOT="$1"
test "$EXPECTED_BOOT" = "$(cat /proc/sys/kernel/random/boot_id)"
exec 9>"$D/edit.lock"
flock -n 9
trap 'echo $? > "$D/edits.exit"' EXIT
for i in {1..1500};do
  test ! -e "$D/PAUSE_AFTER_STAGE"
  if test -e "$D/queue.exit";then break;fi
  kill -0 "$2"
  sleep 10
done
test "$(cat "$D/queue.exit")" = 0
test -f "$D/done.json"
test ! -f "$D/PAUSE_AFTER_STAGE"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
df -B1 -T / "$D"
CUDA_VISIBLE_DEVICES=0 "$T" -IBu edit25.py --gpu
df -B1 -T / "$D"
echo EDIT_EXPORT_DONE
