#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE PYTHONPATH
export CUDA_VISIBLE_DEVICES=''
X=/root/autodl-tmp/_wsjob/s1_geometry_20261231/vis10
N="$(dirname "$X")"
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
df -B1 -T / "$X"
if [ "$1" = check ];then
  "$T" -IBu train10.py check
  "$T" -IBu render10.py --check
  "$T" -IBu edit10.py --check
  "$T" -IBu accept.py --preflight
  echo ALL_CHECKS_PASS
  exit 0
fi
test "$1" = run
test "$2" = "$(cat /proc/sys/kernel/random/boot_id)"
test "$3" = "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
export EXPECTED_BOOT="$2" ACTUAL_GPU="$3"
exec 9>"$X/start.lock"
flock -n 9
test ! -e "$X/queue.json"
trap 'echo $? > "$X/queue.exit"' EXIT
for i in {1..240};do
  test ! -e "$X/PAUSE_AFTER_STAGE"
  if [ -f "$N/finish25/edits.exit" ];then break;fi
  if [ -f "$N/finish25/queue.exit" ];then test "$(cat "$N/finish25/queue.exit")" = 0;fi
  sleep 10
done
test "$(cat "$N/finish25/edits.exit")" = 0
test "$(cat "$N/finish25/queue.exit")" = 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$P" -IBu train10.py run
