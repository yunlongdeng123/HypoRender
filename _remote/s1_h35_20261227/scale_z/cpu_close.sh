#!/bin/bash
# Run on a CPU-only boot after the verified GPU export. Each output gets an independent log.
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
G=/root/autodl-tmp/_wsjob/s1_h35_20261227/scale_z
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
unset PYTHONPATH PYTHONOPTIMIZE
label="$1"
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]]
test ! -e "$G/$label.exit"
trap 'echo $? > "$G/$label.exit"' EXIT
test -s "$G/full/manifest.json"
test -s "$G/35000/receipt.json"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
f="$G/35000"
date -u
cat /proc/sys/kernel/random/boot_id
run(){
  local target="$1"
  shift
  date -u
  echo "$target started"
  if "$@" > "$f/$label-$target.log" 2>&1;then
    echo "$target ok"
  else
    s=$?
    tail -15 "$f/$label-$target.log"
    echo "$target failed $s"
    return "$s"
  fi
}
run all "$P" -Bu scale_z/full/score_all.py --score & a=$!
if ! test -s "$f/post.json"; then run post "$P" -Bu scale_z/post_z.py 35000; fi
run receipts "$P" -Bu receipts.py 35000
run photos "$P" -Bu scale_z/photo_omni/compare.py 35000
run detail bash scale_z/detail.sh 35000 & b=$!
run opacity "$T" -Bu diagnosis/opacity.py 35000 & c=$!
run pose bash diagnosis/pose/run.sh 35000 & e=$!
run images "$P" -Bu diagnosis/images/images.py 35000
run controls "$P" -Bu diagnosis/images/controls.py 35000
run crops "$P" -Bu diagnosis/crops.py Z35
wait "$a"
wait "$b"
run surface "$T" -Bu diagnosis/surface/surface.py 35000 & d=$!
wait "$e"
run allocation "$T" -Bu diagnosis/allocation.py 35000
wait "$c"
wait "$d"
date -u

