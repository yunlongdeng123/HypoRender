#!/bin/bash
set -eu
G=/root/autodl-tmp/_wsjob/s1_surface_20261226
if [ -f "$G/queue.exit" ];then
 if [ "$(cat "$G/queue.exit")" = 0 ];then echo DONE; else echo ERROR "$(cat "$G/phase")" "$(cat "$G/queue.exit")";fi
elif ! kill -0 "$(cat "$G/queue.pid")" 2>/dev/null;then echo ERROR worker_offline
else
 k=$(cat "$G/phase"); n=0
 if [[ "$k" =~ ^[DCE]$ ]];then
    for t in holdout formal_SH formal_R preview test_SH replay test_R;do
        p=$G/$k/job/$t
        if [ -d "$p" ];then
          [ ! -f "$p/steps.jsonl" ] || n=$(wc -l < "$p/steps.jsonl")
          if [ "$t" = formal_SH ];then n=$((n+2000));fi
          if [ "$t" = holdout ];then n=$(ls "$p/pred" |wc -l);fi
          k="$k-$t";break
        fi
    done
 fi
 echo "$k" "$n" "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
fi
