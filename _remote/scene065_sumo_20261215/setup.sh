#!/usr/bin/env bash
# Resolve wheels in a private Python path. Reruns leave the base environment intact.
set -euo pipefail
cd "$(dirname "$0")"
taskset -pc 14,15 $$ >/dev/null
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/root/autodl-tmp/envs/drivingeditor/bin/python
mkdir -p .tools/wheels
if [[ ! -x .tools/full/sumo/bin/sumo ]]; then
    PIP_CONFIG_FILE=/dev/null "$py" -m pip download --index-url https://pypi.tuna.tsinghua.edu.cn/simple --only-binary=:all: --disable-pip-version-check --no-cache-dir --no-deps --require-hashes -r requirements.txt -d .tools/wheels
    "$py" -m pip install --no-index --no-deps --disable-pip-version-check --require-hashes --find-links .tools/wheels --target .tools/full -r requirements.txt
fi
source env.sh
python -B - <<'PY'
import hashlib
import importlib.metadata as md
from pathlib import Path
import libsumo
for row in Path('requirements.txt').read_text().splitlines():
    spec,sha=row.split()
    name,version=spec.split('==')
    path=next(Path('.tools/wheels').glob(name.replace('-','_')+'-'+version+'-*.whl'))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha.split(':')[1]
    assert md.version(name)==version
assert libsumo.getVersion()[1]=='SUMO 1.29.0'
print('Verified',libsumo.getVersion())
PY
