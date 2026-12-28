#!/bin/bash
# Run only after all GPU outputs are closed, guarded and cold-mounted in CPU mode.
set -euo pipefail
cd /root/HypoRender/_remote/s1_vehicle_density_20261228
J=/root/autodl-tmp/_wsjob/s1_vehicle_density_20261228
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset PYTHONPATH PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(cat "$J/run1.exit")" = 0
test "$(cat "$J/current")" = GPU_DONE
test -s "$J/P05/job/complete.json" && test -s "$J/score/P05/manifest.json"
exec 8>"$J/cpu.lock"
flock -n 8
attempt="$1"
test ! -e "$J/$attempt.exit"
echo $$ > "$J/$attempt.pid"
trap 'echo $? > "$J/$attempt.exit"' EXIT
date -u
archive () {
  for tag in test P05; do
    if ! test -s "$J/$tag/archive.json";then
      "$P" -Bu seal.py "$tag" > "$J/$tag/seal.$attempt.log" 2>&1 || return 1
    fi
    echo 0 >"$J/$tag/seal.cpu.exit"
  done
}
archive & p1=$!
(
  if ! test -s score/records/P05.json;then bash score/cpu.sh P05;fi
  echo 0 > "$J/P05/score.cpu.exit"
  test -s quality.json || "$T" -Bu quality.py final
) > "$J/$attempt.metrics.log" 2>&1 & p2=$!
(
  test -s seed_P05.json || "$T" -Bu seed_lineage.py --checkpoint "$J/P05/job/formal_R/complete_002000.pt" --out seed_P05.json
  test -s track_P05.json || "$T" -Bu candidate.py
  test -s contribution_P05.json || "$T" -Bu contribution.py P05
  test -s family_P05.json || "$T" -Bu family.py P05
  test -s footprint_P05.json || "$T" -Bu footprint.py P05
) > "$J/$attempt.family.log" 2>&1 & p3=$!
rc=0
for pid in "$p1" "$p2" "$p3";do wait "$pid" || rc=1;done
test "$rc" = 0
"$P" -Bu receipt.py test P05
if test -s screen_A.json && test -s screen_P05.json;then "$P" -Bu plates.py;fi
date -u
