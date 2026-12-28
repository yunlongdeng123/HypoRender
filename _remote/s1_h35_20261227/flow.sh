#!/bin/bash
# Driver for the two independent comparisons. Invoked only after CPU verification.
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
J=/root/autodl-tmp/_wsjob/s1_h35_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset CUDA_VISIBLE_DEVICES PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
which="$1"
exp="$2"
[[ "$exp" =~ ^[a-zA-Z0-9_-]+$ ]]
armroot=$J/init/$exp/job
tag="${which}_$exp"
test ! -e "$J/$tag.exit"
trap 'echo $? > "$J/$tag.exit"' EXIT
notice(){
  date -u
  echo "$1"
  echo "$1" > "$J/$tag.phase"
}
idle(){
  test "$(cat /proc/sys/kernel/random/boot_id)" = "$(sed -n '2p' "$J/queue.log")"
  test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
}
after(){
  notice "waiting $1"
  while ! test -s "$J/$1.exit"; do
    kill -0 "$(cat "$J/$1.pid")" || exit 10
    sleep 12
  done
  test "$(cat "$J/$1.exit")" = 0
  idle
}
post(){
  test ! -e "$J/post_$1.log"
  nohup bash post.sh "$1" > "$J/post_$1.log" 2>&1 </dev/null &
  echo $! > "$J/post_$1.pid"
}
capture(){
  notice "capture $1"
  idle
  "$T" -Bu init_eval/capture.py "$@" > "$J/${tag}_$1.log" 2>&1
  CUDA_VISIBLE_DEVICES='' "$T" -Bu init_eval/capture.py "$@" --verify
}
scale(){
  notice "H$1"
  idle
  test ! -f "$J/$1.log"
  bash arm.sh "$1" > "$J/$1.log" 2>&1 &
  running=$!
  echo $running > "$J/$1.pid"
  wait "$running"
  after "$1"
  post "$1"
}
case "$which" in
  initial)
    after 20000
    post 20000
    capture D05
    notice "step zero"
    idle
    bash init/run.sh gpu "$exp" all
    capture I05 --checkpoint "$armroot/formal_SH/complete_005000.pt"
    notice "initial GPU complete"
    idle ;;
  subsequent)
    after "initial_$exp"
    for k in 25000 30000 35000;do scale "$k";done
    notice "all GPU complete";idle ;;
  *) exit 5;;
esac

