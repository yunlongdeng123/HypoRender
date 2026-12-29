#!/bin/bash
# Resume the existing pair after the baseline pointer failed outside screen_P10.
set -euo pipefail
J=/root/autodl-tmp/_wsjob/s1_vehicle_timing_20261229
M=/root/HypoRender/_remote/s1_vehicle_timing_20261229/staged
cd "$J"
test "$1" = "$(cat /proc/sys/kernel/random/boot_id)"
test "$2" = "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(cat pair2.exit)" = 1
test "$(cat pair2.current)" = P10
test ! -f pair3.pid
echo $$ >pair3.pid
trap 'echo $? >pair3.exit' EXIT
echo Q10 >pair3.current
R=/root/HypoRender/_remote
W=/root/autodl-tmp/_wsjob
p=$R/s1_vehicle_staged_20261229
q=$R/s1_vehicle_joint_20261229
jp=$W/s1_vehicle_staged_20261229
jq=$W/s1_vehicle_joint_20261229
test ! -f "$jq/extend.pid"
test ! -f "$jq/PAUSE_AFTER_STAGE"
test "$(cat "$jp/extend.exit")" = 0
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
export S1_BOOT="$1" EXPECTED_BOOT="$1" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2
unset PYTHONPATH PYTHONOPTIMIZE CUDA_VISIBLE_DEVICES S1_INIT_LOCK S1_SUPERVISION
for src in "$p" "$q"; do
  prior="$R/s1_vehicle_knn_20261229/tail_actor_L10.json"
  if ! test -f "$src/tail_actor_L10.json";then ln -s "$prior" "$src/tail_actor_L10.json";fi
  test "$src/tail_actor_L10.json" -ef "$prior"
done
cd "$p"
python3 -B - <<'PY'
from pathlib import Path
import hashlib,json
B=Path.cwd()
read=lambda p:json.loads(Path(p).read_bytes())
s=read('screen_P10.json')
t=read('tail_actor_P10.json')
assert s['checkpoint']==t['checkpoint']==read('/root/autodl-tmp/_wsjob/s1_vehicle_staged_20261229/scale_z/10000/receipt.json')['sha256']
assert s['updates']==t['updates']==0 and len(t['rows'])==6 and t['status']=='PASS'
assert s['source']==hashlib.sha256(Path('screen10.py').read_bytes()).hexdigest()
exec(Path('screen10.py').read_text().split("if __name__=='__main__' and sys.argv[1]=='P10':\n")[1].replace('    ',''))
print('Reference verified after path repair',m['checkpoint'],s['checkpoint'],flush=True)
PY
echo GPU_DONE >"$jp/current"
nohup nice -n 15 bash "$p/post10.sh" post10a < /dev/null > "$jp/post10a.log" 2>&1 &
echo $! > "$J/p10_background.pid"
cd "$q"
echo extending_Q10 > "$jq/current"
echo $$ >"$jq/extend.pid"
date -u
code=0
/root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu extend/driver.py low 10000 >"$jq/extend.log" 2>&1 || code=$?
echo "$code" > "$jq/extend.exit"
test "$code" = 0 || exit "$code"
test -s "$jq/scale_z/10000/receipt.json"
test -s "$jq/score/Q10/manifest.json"
echo screen_Q10 > "$jq/current"
/root/autodl-tmp/envs/drivingeditor/bin/python -Bu screen10.py Q10 pair3 >"$jq/pair3.screen.log" 2>&1
test -s screen_Q10.json && test -s tail_actor_Q10.json
echo GPU_DONE > "$jq/current"
echo GPU_DONE > "$J/pair3.current"
date -u
sync
