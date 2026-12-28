#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_supervision_20261228
J=/root/autodl-tmp/_wsjob/s1_vehicle_supervision_20261228
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset PYTHONPATH CUDA_VISIBLE_DEVICES PYTHONOPTIMIZE S1_INIT_LOCK
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export S1_BOOT="$1" S1_SUPERVISION=run
id="$2"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$S1_BOOT"
test ! -e "$J/$id.exit"
echo $$ > "$J/$id.pid"
trap 'echo $? > "$J/$id.exit"' EXIT
date -u
test -c /dev/nvidia0
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)" -ge 23500
mem=$(cat /sys/fs/cgroup/memory.max)
test "$mem" = max || test "$mem" -ge 30000000000
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader
test "$(sha256sum "$J/ready.json"|cut -d' ' -f1)" = "$(sha256sum frozen.json|cut -d' ' -f1)"
for tag in test F1 F2 S1 S2 S3;do
    date -u
    echo "$tag" > "$J/current"
    echo "$tag"
    test ! -e "$J/PAUSE_AFTER_STAGE" || exit 14
    p="$J/$tag"
    if [[ "$tag" = test ]];then flag="$p/coverage.json";else flag="$p/job/complete.json";fi
    if ! test -s "$flag";then
        "$P" -Bu launch.py run "$tag"
    fi
    if [[ "$tag" != test ]] && ! test -s "$J/score/$tag/manifest.json";then
        "$T" -Bu score/bridge.py collect "$tag" "$p/job" >"$J/$id.$tag.collect.log" 2>&1
    fi
    if ! test -f "$p/archive.json"; then
        (set +e; CUDA_VISIBLE_DEVICES='' "$P" -Bu seal.py "$tag" >"$p/seal.$id.log" 2>&1; echo $? > "$p/seal.$id.exit") &
    fi
    if [[ "$tag" != test ]] && test -f score/cpu.sh && ! test -f "score/records/$tag.json";then
        (set +e; CUDA_VISIBLE_DEVICES='' bash score/cpu.sh "$tag" >"$p/score.$id.log" 2>&1; echo $? > "$p/score.$id.exit") &
    fi
    date -u
    echo "VERIFIED $tag"
done
echo "GPU_DONE" > "$J/current"
wait
date -u
echo READY_TO_SWITCH
