#!/bin/bash
# Serial GPU chain from scratch. Each stage has an independent reality check and replay.
set -euo pipefail
A=/root/HypoRender/_remote
U=$A/s1_vehicle_b6_20261229
E=$A/s1_vehicle_timing_20261229/early
W=/root/autodl-tmp/_wsjob
J=$W/s1_vehicle_b6_20261229
G=$W/s1_vehicle_timing_20261229
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
export S1_BOOT="$1" EXPECTED_BOOT="$1" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES S1_INIT_LOCK S1_SUPERVISION Z_SCALE_LOCK
id="$2"
cd "$U"
test "$id" = solo6
test ! -e "$G/$id.pid"
echo $$ >"$G/$id.pid"
trap 'echo $? >"$G/$id.exit"' EXIT
echo U05 > "$G/$id.current"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$S1_BOOT"
test -c /dev/nvidia0
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$3"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(sha256sum "$E/pruning.md" | cut -d' ' -f1)" = 923ad205cf2ee9fe38ab64b799a70e59599afdd1b32cb7d7fc5bba85a9a16dfa
test -s "$E/../audit/prune_rules.json"
test -s "$J/ready.json" && test -s extend/train_z_cpu.json
test ! -e "$G/hold"
test ! -e "$J/run1.pid"
date -u
df -h /root
bash queue.sh "$S1_BOOT" run1 >"$J/run1.log" 2>&1
test "$(cat "$J/run1.exit")" = 0
test -s "$J/score/U05/manifest.json"
test -s screen_U05.json && test -s tail_actor_U05.json
"$P" -Bu extend/driver.py --plan
echo archive_U05 >"$G/$id.current"
test ! -e "$J/post1.pid"
nohup nice -n 14 bash post5.sh post1 < /dev/null >"$J/post1.log" 2>&1 &
echo $! > "$G/u05_background.pid"
# Retire only verified, inactive engineering and rolling snapshots to make room.
for i in $(seq 1 110); do
    free=$(df -B1 --output=avail /root|tail -1)
    if test "$free" -gt 4300000000;then break;fi
    if test -s "$J/post1.exit";then break;fi
    sleep 2
done
test "$free" -gt 4200000000
test ! -e "$G/hold" && test ! -e "$J/PAUSE_AFTER_STAGE"
test ! -e "$J/extend.pid"
echo U10 >"$G/$id.current"
echo extending_U10 >"$J/current"
echo $$ > "$J/extend.pid"
date -u
df -h /root
code=0
"$P" -Bu extend/driver.py low 10000 >"$J/extend.log" 2>&1 || code=$?
echo "$code" > "$J/extend.exit"
test "$code" = 0 || exit "$code"
test -s "$J/scale_z/10000/receipt.json" && test -s "$J/score/U10/manifest.json"
echo screen_U10 >"$J/current"
"$T" -Bu screen10.py U10 "$id" >"$J/$id.screen.log" 2>&1
test -s screen_U10.json && test -s tail_actor_U10.json
echo GPU_DONE >"$J/current"
echo GPU_DONE >"$G/$id.current"
date -u
sync
