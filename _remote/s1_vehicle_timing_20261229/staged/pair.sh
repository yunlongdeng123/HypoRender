#!/bin/bash
set -euo pipefail
cd /root/HypoRender
J=/root/autodl-tmp/_wsjob
HERE=$J/s1_vehicle_timing_20261229
boot="$1"
attempt="$2"
test "$boot" = "$(cat /proc/sys/kernel/random/boot_id)"
test "$attempt" = pair1
test ! -e "$HERE/$attempt.pid"
echo $$ > "$HERE/$attempt.pid"
trap 'echo $? > "$HERE/$attempt.exit"' EXIT
test -c /dev/nvidia0
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$3"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for arm in staged joint; do
    case "$arm" in staged) tag=P05;; joint) tag=Q05;; esac
    key=s1_vehicle_${arm}_20261229
    src=/root/HypoRender/_remote/$key
    run=$J/$key
    test ! -e "$HERE/hold"
    test ! -e "$run/run1.pid"
    printf '%s\n' "$tag" > "$HERE/$attempt.current"
    date -u
    df -hT "$run"
    bash "$src/queue.sh" "$boot" run1 >"$run/run1.log" 2>&1
    test "$(cat "$run/run1.exit")" = 0
    test -s "$run/score/$tag/manifest.json"
    test -s "$src/screen_$tag.json"
    test -s "$src/tail_actor_$tag.json"
    if test "$arm" = staged;then
        # Only touch closed P05 snapshots while Q05 is using the GPU.
        nohup nice -n 15 bash "$src/post5.sh" post1 < /dev/null >"$run/post1.log" 2>&1 &
        echo $! > "$HERE/p_background.pid"
    fi
done
echo "GPU_DONE" > "$HERE/$attempt.current"
date -u
sync
