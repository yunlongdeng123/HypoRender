#!/usr/bin/env bash
# Run one phase at a time. The remote tmpfs is too small to stage both models.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
test -s verified.json
test -s fixed/summary.json
q=/root/autodl-tmp/envs/qwen-image21/bin/python
rt=/root/autodl-tmp/_wsjob/S1_qwen_probe_20261201
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache"
export CUDA_CACHE_PATH="$PWD/.nv" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -Bu stage.py fixed release
python3 -Bu stage.py pe
PYTHONPATH="$rt/compat:$rt/runtime" "$q" -Bu prompts.py
python3 -Bu stage.py pe release
python3 -Bu stage.py fixed shared
bash run.sh pe

