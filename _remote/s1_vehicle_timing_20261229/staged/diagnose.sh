#!/bin/bash
# Paired post-training audit of closed checkpoints only. Run after post5 / post10 exit 0.
set -euo pipefail
cd "$(dirname "$0")"
M=$PWD
C=$(dirname "$M")
X=$(basename "$C")
W=/root/autodl-tmp/_wsjob
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "$1" in
  P05|P10) key=staged; a=B2; n=3;;
  Q05|Q10) key=joint; a=B1+B2; n=4;;
  *) exit 2;;
esac
j=$W/s1_vehicle_${key}_20261229
d=$(dirname "$C")/s1_vehicle_${key}_20261229
test -s "$d/records/$1.json"
test -s "$d/tail_actor_$1.json"
test -s "$j/score/$1/manifest.json"
root="$j/${1:0:1}05/job"
parts=("$root/formal_R" "$root/formal_SH")
k=5
if [[ $1 == ?10 ]];then parts+=("$j/scale_z/10000/run"); k=10; fi
if ! test -s "pressure_$1.json";then
 python3 -B ../audit/inspect_capacity.py --arm "$a" --out "$M/pressure_$1.json" "${parts[@]}"
fi
python3 -B -c 'import json,sys;x=json.load(open("pressure_"+sys.argv[1]+".json"));assert x["complete"] and x["formal"] and x["through"]==int(sys.argv[2])*1000' "$1" "$k"
if ! test -s "../audit/mass_$1.json";then
 nice -n 15 ionice -c3 "$T" -Bu ../audit/actor_mass.py "$1"
fi
nice -n 15 "$P" -Bu factor.py "$k" "$n"
if [[ $n == 4 ]]; then
 nice -n 15 "$P" -Bu plates.py "$k"
 nice -n 15 "$P" -Bu uncertainty.py "$k" "$n" --write
fi
echo "PASS $1"
