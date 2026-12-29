#!/usr/bin/env bash
# Invoke with the manually selected 10K arm, confirmed checkpoint SHA-256, boot UUID and GPU UUID.
set -euo pipefail
policy=$(cd "$(dirname "$0")" && pwd -P)
base=/root/autodl-tmp/_wsjob
control=s1_vehicle_b6_20261229
candidate=s1_vehicle_guarded_20261230
state="$base/$candidate"
cpu=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
unset CUDA_VISIBLE_DEVICES PYTHONOPTIMIZE PYTHONPATH S1_SUPERVISION S1_INIT_LOCK Z_SCALE_LOCK H35_LOCK
case "$1" in
  U) selected="$control";;
  V) selected="$candidate";;
  *) exit 2;;
esac
arm="$1"
export S1_BOOT="$3" EXPECTED_BOOT="$3"
gpu="$4"
job="$base/$selected"
code="$(dirname "$policy")/$selected"
cd "$code"
guard(){
 test "$(cat /proc/sys/kernel/random/boot_id)" = "$S1_BOOT"
 test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$gpu"
 test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
 test ! -e "$base/s1_vehicle_timing_20261229/hold"
 for root in "$state" "$base/$control" /; do
   test ! -e "$root/PAUSE_AFTER_STAGE"
   test "$(df -B1 --output=avail "$root" | tail -1)" -gt 30000000000
 done
 date -u
 df -B1 -T / "$job" | tail -1
}
cpu_only(){ CUDA_VISIBLE_DEVICES='' nice -n 18 "$cpu" -Bu "$@"; }
idle(){
 for i in {1..15}; do
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && return
    sleep 1
 done
 return 1
}
guard
test "$(cat "$base/$control/queue_start.exit")" = 0
test "$(cat "$state/follow.exit")" = 0
test "$(cat "$state/current")" = evaluated_10k
test -s "$state/V10_vs_U10.json"
test ! -e "$state/scale_active.pid"
test ! -e "$state/scale_done.exit"
exec 8>"$state/scale.lock"
flock -n 8
idle
cpu_only -I - "$arm" "$2" "$policy" "$state" <<'PY'
import sys,os,hashlib,json
from pathlib import Path
arm,expected,policy,state=sys.argv[1:]
policy,state=Path(policy),Path(state)
read=lambda p:json.loads(p.read_bytes())
t=arm+'10'
assert arm in ('U','V') and len(expected)==64
receipt=read(Path('records')/(t+'.json'))
assert receipt['matched_draws']==receipt['B2_matched_draws']==10000
assert receipt['hardware']['boot']==os.environ['S1_BOOT']
assert receipt['checkpoints'][t]['sha']==expected
scores={tag:read(policy/'benchmark'/(tag+'.json')) for tag in ('U10','V10')}
pair=read(state/'V10_vs_U10.json')
assert pair['order']==['V10','U10'] and pair['checkpoints']==[scores[tag]['evidence']['checkpoint'] for tag in pair['order']]
assert scores[t]['status']=='PASS' and scores[t]['evidence']['checkpoint']==expected
assert read(Path('tail_actor_'+t+'.json'))['gaussians']>0
print('SELECTED',arm,expected)
PY
echo $$ > "$state/scale_active.pid"
trap 'echo $? > "$state/scale_done.exit"' EXIT
for p in "$state"/monitor/monitor.pid;do
 if ! test -s "$p" || ! kill -0 "$(cat "$p")" 2>/dev/null;then
  nohup setsid env CUDA_VISIBLE_DEVICES='' nice -n 19 "$cpu" -IBu "$policy/progress.py" "$S1_BOOT" 8>&- >>"$state/monitor/monitor.log" 2>&1 </dev/null &
 fi
done
echo "$arm" > "$state/selected"
echo high > "$state/scale_phase"
"$cpu" -Bu extend/driver.py high 15000 20000 25000
guard
for k in 15000 20000 25000;do test -s "$job/scale_z/$k/receipt.json";done
echo tail > "$state/scale_phase"
idle
CUDA_VISIBLE_DEVICES=0 "$policy/benchmark/tail25.py" "$arm"25 --gpu
echo scoring > "$state/scale_phase"
cpu_only extend/driver.py --verify 15000 20000 25000
cpu_only extend/driver.py --archive high 15000 20000 25000 &
archive=$!
for k in 15 20 25;do
 guard
 cpu_only -I "$policy/benchmark/benchmark.py" "$job/score/$arm$k" --write > "$state/$arm$k.benchmark.log" 2>&1
done
wait "$archive"
guard
echo verification > "$state/scale_phase"
cpu_only -I "$policy/close25.py" "$arm" --write
for ref in Z25 Omni;do
 path="$policy/benchmark/$(printf '%s25_vs_%s' "$arm" "$ref")"
 test ! -e "$path.json"
 cpu_only -I "$policy/benchmark/paired.py" "$arm"25 "$ref" > "$path.tmp"
 mv -T "$path.tmp" "$path.json"
done
cpu_only -I "$policy/scorecard.py" --write
echo verified_25k > "$state/scale_phase"
date -u
df -B1 -T / "$job" | tail -1
