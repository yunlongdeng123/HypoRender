#!/usr/bin/env bash
# Start one independent candidate only after the formal control and its scores close.
set -euo pipefail
policy=$(cd "$(dirname "$0")" && pwd -P)
code=$(dirname "$policy")
runs=/root/autodl-tmp/_wsjob
control=$runs/s1_vehicle_b6_20261229
target=$runs/s1_vehicle_guarded_20261230
timing=$runs/s1_vehicle_timing_20261229
cpu=/root/autodl-tmp/envs/hyporender-cpu/bin/python
cuda=/root/autodl-tmp/envs/drivingeditor/bin/python
export S1_BOOT="$1" EXPECTED_BOOT="$1" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH CUDA_VISIBLE_DEVICES PYTHONOPTIMIZE S1_INIT_LOCK S1_SUPERVISION Z_SCALE_LOCK
cd "$code/s1_vehicle_guarded_20261230"
exec 8>"$target/controller.lock"
flock -n 8
test ! -e "$target/follow.pid"
echo $$ > "$target/follow.pid"
trap 'echo $? > "$target/follow.exit"' EXIT
check_stage() {
    test "$(cat /proc/sys/kernel/random/boot_id)" = "$S1_BOOT"
    test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
    test "$(df -B1 --output=avail "$target" | tail -1)" -gt 30000000000
    test ! -e "$timing/hold"
    test ! -e "$target/PAUSE_AFTER_STAGE"
    test ! -e "$control/PAUSE_AFTER_STAGE"
    date -u
    df -B1 -T / "$target" | tail -1
}
check_stage
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$2"
test ! -e "$target/test"
echo awaiting_B6 > "$target/current"
pid=$(cat "$control/queue_start.pid")
until test -s "$control/queue_start.exit"; do
    if ! kill -0 "$pid" 2>/dev/null; then
        sleep 2
        test -s "$control/queue_start.exit" || exit 4
    fi
    test ! -e "$timing/hold"
    test ! -e "$target/PAUSE_AFTER_STAGE"
    sleep 30
done
test "$(cat "$control/queue_start.exit")" = 0
check_stage
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
CUDA_VISIBLE_DEVICES='' "$cpu" -IB "$policy/audit_b6.py" --write
CUDA_VISIBLE_DEVICES='' "$cpu" -Bu "$policy/admit.py"
echo test > "$target/current"
bash queue.sh "$S1_BOOT" run1 > "$target/run1.log" 2>&1 &
first=$!
# Score the control in parallel with the new smoke, with no GPU context.
CUDA_VISIBLE_DEVICES='' nice -n 18 "$cpu" -IB "$policy/benchmark/benchmark.py" "$control/score/U10" --write > "$target/U10.benchmark.log" 2>&1 &
score_u=$!
wait "$first"
test "$(cat "$target/run1.exit")" = 0
test -s screen_V05.json
test -s tail_actor_V05.json
check_stage
"$cpu" -Bu extend/driver.py --plan
nice -n 14 bash post5.sh post1 >"$target/post1.log" 2>&1 &
post=$!
echo extending_V10 > "$target/current"
code=0
"$cpu" -Bu extend/driver.py low 10000 >"$target/extend.log" 2>&1 || code=$?
echo "$code" > "$target/extend.exit"
test "$code" = 0 || exit "$code"
test -s "$target/scale_z/10000/receipt.json"
test -s "$target/score/V10/manifest.json"
echo screen_V10 > "$target/current"
"$cuda" -Bu screen10.py V10 guarded > "$target/guarded.screen.log" 2>&1
test -s screen_V10.json
test -s tail_actor_V10.json
echo score_V10 > "$target/current"
check_stage
wait "$post"
bash post10.sh post10 > "$target/post10.log" 2>&1 &
finish=$!
CUDA_VISIBLE_DEVICES='' nice -n 18 "$cpu" -IB "$policy/benchmark/benchmark.py" "$target/score/V10" --write > "$target/V10.benchmark.log" 2>&1
wait "$finish"
wait "$score_u"
CUDA_VISIBLE_DEVICES='' "$cpu" -IB "$policy/benchmark/paired.py" V10 U10 > "$target/V10_vs_U10.tmp"
mv -T "$target/V10_vs_U10.tmp" "$target/V10_vs_U10.json"
echo evaluated_10k > "$target/current"
date -u
df -B1 -T / "$target" | tail -1
