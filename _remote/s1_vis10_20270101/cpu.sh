#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE PYTHONPATH
X=/root/autodl-tmp/_wsjob/s1_geometry_20261231/vis10
Y=/root/autodl-tmp/_wsjob/s1_geometry_20261231/finish25
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
test ! -e /dev/nvidia0
test "$(cat "$X/queue.exit")" = 0
test "$(cat "$X/edits.exit")" = 0
exec 8>"$X/cpu.lock"
flock -n 8
trap 'echo $? > "$X/cpu.exit"' EXIT
df -B1 -T / "$X"
function verify_render(){
  "$T" -IBu render10.py --verify
  "$T" -IBu edit10.py --verify
  "$P" -IBu geometry.py
  "$P" -IBu geometry.py --verify
  echo GEOMETRY_COMPLETE
}
verify_render >"$X/measure.log" 2>&1 &
worker=$!
status=0
"$T" -IBu accept.py --run --jobs 4 || status=$?
wait "$worker" || status=1
test "$status" = 0
df -B1 -T / "$X"
"$T" -IBu accept.py --verify
# The two image evaluations are independent. Only the paired report reads
# the 25K control. Wait for its verified receipt if the jobs overlap.
for i in {1..120};do
  if test -s "$Y/cpu.exit";then break;fi
  sleep 3
done
test "$(cat "$Y/cpu.exit")" = 0
"$P" -IBu inputs.py
"$P" -IBu inputs.py --verify
df -B1 -T / "$X"
echo CPU_COMPLETE
