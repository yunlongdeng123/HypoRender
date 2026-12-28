#!/bin/bash
# CPU-only diagnostics and evidence preparation. End on a failed training stage.
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227
J=/root/autodl-tmp/_wsjob/s1_h35_20261227
G=$J/coord
Z=$G/trials/z1/job
T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
unset PYTHONPATH
trap 'echo $? > "$G/side.exit"' EXIT
await_file(){
  while ! test -s "$1"; do
    ! test -s "$G/z1.exit" || exit 6
    ! test -s "$J/initial_r1.exit" || test "$(cat "$J/initial_r1.exit")" = 0
    sleep 15
  done
}
date -u
await_file "$J/init/r1/job/complete.json"
test -s coord/guard/results/I05.json || bash coord/guard/run_guard.sh eval I05
for branch in test_R formal_R;do
  if test "$branch" = test_R; then label=z1_smoke;else label=z1;fi
  await_file "$Z/$branch/finished.json"
  date -u
  "$T" -Bu coord/targets/audit_training.py "$Z/$branch"
  bash coord/guard/run_guard.sh corrected --label "$label" --checkpoint "$Z/$branch/complete_002000.pt"
  bash coord/guard/run_guard.sh verify "$label"
done
await_file "$Z/formal_SH/finished.json"
"$T" -Bu coord/targets/audit_training.py "$Z/formal_SH"
bash coord/guard/run_guard.sh eval Z05
date -u

