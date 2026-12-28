#!/bin/bash
# Re-score the last verified checkpoint on a CPU-only host. Never resumes training.
set -eu
cd /root/HypoRender/_remote/s1_h35_20261227
G=/root/autodl-tmp/_wsjob/s1_h35_20261227/scale_z
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
unset PYTHONPATH
test -s "$G/25000/post.json"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
D="$G/25000"
tag="$1"
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]]
test ! -e "$D/$tag.exit"
trap 'echo $? > "$D/$tag.exit"' EXIT
run(){
  local target="$1"
  shift
  date -u
  if "$@" > "$D/$tag-$target.log" 2>&1;then echo "$target ok"
  else s=$?;tail -13 "$D/$tag-$target.log";echo "$target failed $s";return "$s";fi
}
run opacity "$T" -Bu diagnosis/opacity.py 25000 & a=$!
run pose bash diagnosis/pose/run.sh 25000 & b=$!
run surface "$T" -Bu diagnosis/surface/surface.py 25000 & c=$!
run images "$P" -Bu diagnosis/images/images.py 25000
run controls "$P" -Bu diagnosis/images/controls.py 25000
run crops "$P" -Bu diagnosis/crops.py Z25
run allocation "$T" -Bu diagnosis/allocation.py 25000
wait "$a"
wait "$b"
wait "$c"
date -u
