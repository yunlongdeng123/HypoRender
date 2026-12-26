#!/bin/bash
set -eu
V=/root/autodl-tmp/_wsjob/s1_median_seam_20261226
D=$V/road
if [ -f "$D/worker.exit" ];then
 if [ "$(cat "$D/worker.exit")" = 0 ];then echo DONE;else echo ERROR "worker $(cat "$D/worker.exit")";fi
elif [ -f "$V/native.exit" ] && [ "$(cat "$V/native.exit")" != 0 ];then echo ERROR native
elif ! kill -0 "$(cat "$D/worker.pid")" 2>/dev/null;then echo ERROR worker_offline
else
 for t in holdout formal_SH formal_R preview test_SH replay test_R;do
    p=$D/job/$t
    if [ -d "$p" ];then
        n=0
        [ ! -f "$p/steps.jsonl" ] || n=$(wc -l < "$p/steps.jsonl")
        echo "$t" "$n" "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
        exit 0
    fi
 done
 echo native "$(ls "$V/native/layers"|wc -l)"
fi
