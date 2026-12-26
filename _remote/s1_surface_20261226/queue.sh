#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
G=/root/autodl-tmp/_wsjob/s1_surface_20261226
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
trap 'echo $? > "$G/queue.exit"' EXIT
phase(){ echo "$1" >"$G/phase.part"; mv "$G/phase.part" "$G/phase"; date -u; echo "$1"; }
train(){
 local k="$1"
 phase "$k"
 test ! -e "$G/$k/job"
 "$T" -Bu stage_space.py "$k" >"$G/$k/worker.log" 2>&1 &
 local p=$!
 echo "$p" > "$G/$k/worker.pid"
 local code=0
 wait "$p" || code=$?
 echo "$code" > "$G/$k/worker.exit"
 test "$code" = 0
 test -s "$G/$k/mass/receipt.json"
 test -s "$G/$k/appearance/capture.json"
}
train D
"$P" -Bu archive_cold.py D > "$G/D/archive.log" 2>&1 &
one=$!
for base in A B; do
 phase "reference-$base"
 "$T" -Bu mass.py "$base" >"$G/mass-$base.log" 2>&1
done
wait "$one"
train C
"$P" -Bu archive_cold.py C >"$G/C/archive.log" 2>&1 &
two=$!
train E
wait "$two"
if [ -f "$G/teacher_ready.sha256" ]; then
 phase teacher
 sha256sum -c "$G/teacher_ready.sha256"
 bash teacher_stage.sh >"$G/teacher.log" 2>&1
fi
phase complete
