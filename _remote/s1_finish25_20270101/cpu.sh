#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE PYTHONPATH
D=/root/autodl-tmp/_wsjob/s1_geometry_20261231/finish25
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
test ! -e /dev/nvidia0
test "$(cat "$D/queue.exit")" = 0
test "$(cat "$D/edits.exit")" = 0
exec 9>"$D/cpu.lock"
flock -n 9
trap 'echo $? > "$D/cpu.exit"' EXIT
df -B1 -T / "$D"
function measure_edits(){
   "$T" -IBu edit25.py --verify
   "$P" -IBu lineage.py
   "$P" -IBu lineage.py --verify
   "$P" -IBu handoff_test.py
   "$P" -IBu handoff.py "$D/edits" "$D/handoff"
   "$P" -IBu handoff.py "$D/edits" "$D/handoff" --verify
   "$P" -IBu pair.py
   "$P" -IBu pair.py --verify
}
measure_edits >"$D/measure.log" 2>&1 &
pid=$!
status=0
"$T" -IBu accept.py --run --jobs 4 || status=$?
wait "$pid" || status=1
test "$status" = 0
df -B1 -T / "$D"
"$T" -IBu accept.py --verify
"$P" -IBu results.py
"$P" -IBu results.py --verify
df -B1 -T / "$D"
echo CPU_COMPLETE
