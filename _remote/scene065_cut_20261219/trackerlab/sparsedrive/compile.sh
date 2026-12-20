#!/usr/bin/env bash
# Offline build with the isolated CUDA 11.8 toolkit. Does not require any GPU.
set -euo pipefail
cd "$(dirname "$0")"
export V=$PWD PY=$PWD/../../uniad/venv/bin/python
export CUDA_VISIBLE_DEVICES='' FORCE_CUDA=1 CUDA_HOME="$V/cuda"
export CXX=/usr/bin/g++-11 CC=/usr/bin/gcc-11
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$V/overlay:$V/src"
export LD_LIBRARY_PATH="$V/cuda/lib64:$V/../../uniad/venv/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export MAX_JOBS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CFLAGS="-O0 -g0" CXXFLAGS="-O0 -g0" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9+PTX}"
cd "$V/src/projects/mmdet3d_plugin/ops"
"$PY" setup.py build_ext --inplace
cd "$V"
"$PY" -B - <<'PY'
import json, torch, flash_attn
from pathlib import Path
from model import build,sha
assert not torch.cuda.is_available()
model,n=build('cuda_import_only')
from projects.mmdet3d_plugin.ops import deformable_aggregation_ext as ext
report=dict(torch=torch.__version__,cuda=torch.version.cuda,flash=flash_attn.__version__,
            ext_sha256=sha(ext.__file__),native_states=n,forward=False)
Path("native_import.json").write_text(json.dumps(report,indent=2))
print(report)
PY
