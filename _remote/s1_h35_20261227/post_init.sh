#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
J=/root/autodl-tmp/_wsjob/s1_h35_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
exp=$1
[[ "$exp" =~ ^[a-zA-Z0-9_-]+$ ]]
armroot=$J/init/$exp/job
while ! test -s "$J/initial_$exp.exit";do
  kill -0 "$(cat "$J/initial_$exp.pid")" || exit 7
  sleep 9
done
test "$(cat "$J/initial_$exp.exit")" = 0
trap 'echo $? > "$J/postinit_$exp.exit"' EXIT
bash init_eval/score.sh > "$J/score_$exp.log" 2>&1 &
score=$!
"$T" -Bu family.py "I02=$armroot/formal_R/complete_002000.pt" "I05=$armroot/formal_SH/complete_005000.pt"
"$P" -Bu cases.py D05 I05
"$P" -Bu archive_init.py "$exp"
wait "$score"
date -u

