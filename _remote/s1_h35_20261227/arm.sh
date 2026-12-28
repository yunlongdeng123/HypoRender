#!/bin/bash
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
O=/root/autodl-tmp/_wsjob/s1_h35_20261227
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset CUDA_VISIBLE_DEVICES PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
tag="$1"
if [[ "$tag" = preview ]];then
 for i in {1..480};do
    test -s "$O/preview.exit" && break
    kill -0 "$(cat "$O/preview.pid")" || exit 4
    sleep 5
 done
 test "$(cat "$O/preview.exit")" = 0
 tag=20000
fi
untilpass(){
 local step=$1
 test -s "$O/eval/$step/manifest.json"
 CUDA_VISIBLE_DEVICES='' "$T" -Bu eval/capture.py "$step" --verify
}
if [[ "$tag" = 20000 ]];then
 untilpass replay
 test -s "$O/scale/smoke_passed.json"
fi
test ! -f "$O/$tag.exit"
trap 'echo $? > "$O/$tag.exit"' EXIT
date -u
bash stage.sh "$tag"
untilpass "$tag"
sync
date -u
