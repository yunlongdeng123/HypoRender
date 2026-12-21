#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
A=/root/HypoRender/_remote/scene065_consistency_20261221
D=/root/autodl-tmp/_wsjob/scene065_consistency_20261221
O=$D/omni
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
cd "$A"
test -f "$O/renders/complete.json"
if ! test -f "$O/all/inputs.json"; then "$P" -Bu omni_map.py all;fi
exec 9>"$O/cpu.lock"
flock -n 9
id=$(date +%s)
log="$O/all"
if ! test -f "$log/visual.json"; then
    /root/autodl-tmp/envs/drivingeditor/bin/python -Bu omni/visual.py "$log" >"$log/visual.$id.log" 2>&1 &
    v=$!
else v=""; fi
"$P" -Bu omni_score.py all >"$log/score.$id.log" 2>&1 &
g=$!
r=0
if ! wait "$g"; then r=1;fi
if [ -n "$v" ] && ! wait "$v";then r=1;fi
ls -lh "$log"/*.json
exit "$r"
