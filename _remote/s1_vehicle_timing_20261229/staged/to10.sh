#!/bin/bash
# Continuation controller, started independently of the 0-5K workers.
set -euo pipefail
R=/root/HypoRender/_remote
W=/root/autodl-tmp/_wsjob
N=s1_vehicle_timing_20261229
A=$R/$N
J=$W/$N
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES S1_INIT_LOCK S1_SUPERVISION
export S1_BOOT="$1" EXPECTED_BOOT="$1" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2
id="$2"
test "$id" = pair2
test ! -e "$J/$id.pid"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$S1_BOOT"
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$3"
test -s "$J/pair1.pid"
echo $$ >"$J/$id.pid"
trap 'echo $? >"$J/$id.exit"' EXIT
echo pending_5K > "$J/$id.current"
while ! test -s "$J/pair1.exit"; do
    kill -0 "$(cat "$J/pair1.pid")" || { sleep 2; test -s "$J/pair1.exit" || exit 11; }
    sleep 3
done
test "$(cat "$J/pair1.exit")" = 0
test "$(cat "$J/pair1.current")" = GPU_DONE
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
for k in staged joint; do
    src="$R/s1_vehicle_${k}_20261229"
    w="$W/s1_vehicle_${k}_20261229"
    test -s "$w/run1.exit" && test "$(cat "$w/run1.exit")" = 0 || exit 12
    cd "$src"
    "$P" -Bu extend/driver.py --plan
done
w="$W/s1_vehicle_joint_20261229"
if ! test -e "$w/post1.pid";then
    nohup nice -n 15 bash "$R/s1_vehicle_joint_20261229/post5.sh" post1 < /dev/null >"$w/post1.log" 2>&1 &
    echo $! > "$J/q_background.pid"
fi
for k in staged joint; do
    case "$k" in staged) tag=P10;; joint) tag=Q10;; esac
    src="$R/s1_vehicle_${k}_20261229"
    w="$W/s1_vehicle_${k}_20261229"
    cd "$src"
    test ! -e "$w/extend.pid"
    test ! -e "$w/PAUSE_AFTER_STAGE"
    test ! -e "$J/hold"
    echo "$tag" > "$J/$id.current"
    echo "extending_$tag" > "$w/current"
    date -u
    df -hT /root
    echo $$ > "$w/extend.pid"
    code=0
    "$P" -Bu extend/driver.py low 10000 >"$w/extend.log" 2>&1 || code=$?
    echo "$code" > "$w/extend.exit"
    test "$code" = 0 || exit "$code"
    test -s "$w/scale_z/10000/receipt.json"
    test -s "$w/score/$tag/manifest.json"
    echo "screen_$tag" > "$w/current"
    "$T" -Bu screen10.py "$tag" pair2 >"$w/pair2.screen.log" 2>&1
    test -s "$src/screen_$tag.json" && test -s "$src/tail_actor_$tag.json"
    echo GPU_DONE > "$w/current"
    if test "$k" = staged;then
        nohup nice -n 15 bash "$src/post10.sh" post10a < /dev/null > "$w/post10a.log" 2>&1 &
        echo $! > "$J/p10_background.pid"
    fi
done
echo GPU_DONE > "$J/$id.current"
date -u
sync
