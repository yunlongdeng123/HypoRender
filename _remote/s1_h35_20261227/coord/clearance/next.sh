#!/bin/bash
# Freeze the candidate before checking its held-out projections.
set -eu
cd /root/HypoRender/_remote/s1_h35_20261227
G=/root/autodl-tmp/_wsjob/s1_h35_20261227
S=$G/scale_z
F=$G/coord/clearance
T=/root/autodl-tmp/envs/drivingeditor/bin/python
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES
export PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
label=$1; base=$2;tag=$3
test ! -e "$F/$label.exit"
trap 'echo $? > "$F/$label.exit"' EXIT
while ! test -s "$S/$base.exit";do
 kill -0 "$(cat "$S/$base.pid")" 2>/dev/null || exit 8
 sleep 6
done
test "$(cat "$S/$base.exit")" = 0
test "$(cat /proc/sys/kernel/random/boot_id)" = "$(sed -n '2p' "$G/queue.log")"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
date -u
if ! test -s "$F/$tag/manifest.json";then
  CUDA_VISIBLE_DEVICES='' "$T" -Bu coord/clearance/select_mask.py "$tag" >"$F/${label}_select.log" 2>&1 & p=$!
else p='';fi
if test "$tag" = Z10;then
   "$T" -Bu coord/clearance/frozen.py Z05 "$label" >"$F/${label}_Z05.log" 2>&1
fi
if test -n "$p";then wait "$p";fi
date -u
"$T" -Bu coord/clearance/frozen.py "$tag" "$label" >"$F/${label}_$tag.log" 2>&1
date -u

