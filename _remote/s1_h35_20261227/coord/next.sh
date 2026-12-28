#!/bin/bash
# Replay a post-hoc failure in isolation, then advance the unchanged training arm.
set -eu
cd /root/HypoRender/_remote/s1_h35_20261227
G=/root/autodl-tmp/_wsjob/s1_h35_20261227
S=$G/scale_z
T=/root/autodl-tmp/envs/drivingeditor/bin/python
key=$1
base=$2
batch=$3
test ! -e "$G/coord/$key.log"
while ! test -s "$S/$base.exit";do
 kill -0 "$(cat "$S/$base.pid")" 2>/dev/null || exit 8
 sleep 4
done
test "$(cat "$S/$base.exit")" = 0
test -s "$S/low_passed.json"
test "$(cat /proc/sys/kernel/random/boot_id)" = "$(sed -n '2p' "$G/queue.log")"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES
export PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2
echo $$ >"$G/coord/$key.pid"
date -u
ret=0
"$T" -Bu coord/test69.py "$key" >"$G/coord/$key.log" 2>&1 || ret=$?
echo $ret >"$G/coord/$key.exit"
date -u
test "$ret" = 0
test -s "$G/coord/$key/gpu.json"
test ! -e "$S/$batch.log"
echo $$ >"$S/$batch.pid"
exec bash scale_z/run.sh "$batch" 10000 >"$S/$batch.log" 2>&1

