#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
T=$(dirname "$D")
J=$(dirname "$T")
PY="$J/uniad/venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-verify} == capture ]]; then
  dest=${2:?specify a new sibling directory, e.g. sdvalid_repeat_01}
  [[ $dest =~ ^sdvalid_[a-zA-Z0-9_]+$ ]]
  mkdir "$T/$dest"
  cp "$D"/{collect,oracle,oracle_test,coordinates,metrics,score_captures}.py "$T/$dest/"
  D="$T/$dest"
  "$PY" -B "$D/coordinates.py" >"$D/coordinates.log"
  args=(real/0/speed/11 native/0/speed/11 base/0/speed/11 L1/0/speed/11 real/0/iso/11 native/0/iso/11 real/4/iso/11 native/4/iso/11)
  run_sd() {
    bash "$T/diag/run.sh" cuda sd "../$dest/collect" "$@" >"$D/$1.log" 2>&1
  }
  run_sd gpucheck real/0/ref/3 L1/0/ref/3 native/0/iso/3
  run_sd gpu01 base/0/ref/11 L1/0/ref/11 real/0/ref/27 native/0/ref/27 real/4/ref/27 native/4/ref/27 "${args[@]}"
  for id in gpu02 gpu03; do
    run_sd "$id" base/0/plain/11 L1/0/plain/11 real/0/plain/11 native/0/plain/11 real/4/plain/11 native/4/plain/11 "${args[@]}"
  done
elif [[ ${1:-verify} != verify ]]; then
  exit 2
fi
cd "$D"
export CUDA_VISIBLE_DEVICES=''
"$PY" -B oracle_test.py | tail -1
"$PY" -B score_captures.py gpu01 gpu02 gpu03
"$PY" -B - <<'PY'
import json,hashlib
from pathlib import Path
count=0
for folder in sorted(Path('.').glob('gpu0[123]/scores/*.json')):
    data=json.loads(folder.read_bytes())
    for r in data['rows']:
        path=folder.parents[1]/folder.stem/('raw%03d.pt'%r['raw'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['capture_sha'],path
        count+=1
assert count==262
print(count,'rank inputs verified')
PY
"$PY" -B metrics.py
if [[ -e cpu.sha ]]; then
  sha256sum -c cpu.sha
else
  sha256sum sdvalid_data.js analysis.json >cpu.sha
  "$PY" -B metrics.py
  sha256sum -c cpu.sha
fi
