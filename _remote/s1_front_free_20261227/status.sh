#!/bin/bash
set -eu
G=/root/autodl-tmp/_wsjob/s1_front_free_20261227
if [ -e "$G/controller.exit" ];then
 if [ "$(cat "$G/controller.exit")" = 0 ];then echo DONE; else echo ERROR "$(tail -c 230 "$G/controller.log")";fi
elif ! kill -0 "$(cat "$G/controller.pid")" 2>/dev/null;then echo ERROR offline
else
 k=init;n=0
 if [ -e "$G/phase.json" ];then k=$(sed -n 's/.*"phase": "\([^"]*\)".*/\1/p' "$G/phase.json");fi
 case "$k" in
 smoke|replay) f="$G/engineering/$k/steps.jsonl";;
 F10|F15) f="$G/$k/job/formal_SH/steps.jsonl";;
 *) f="$G/missing";;
 esac
 if [ -f "$f" ];then n=$(tail -n1 "$f" | sed -n 's/.*"step": \([0-9]*\).*/\1/p');fi
 echo "$k" "${n:-0}" "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" "$(df -BM --output=avail "$G" | tail -1 | tr -d ' ')"
fi
