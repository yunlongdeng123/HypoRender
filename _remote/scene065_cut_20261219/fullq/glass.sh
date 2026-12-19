#!/usr/bin/env bash
# CPU dry-run first. Only an explicit infer requests one GPU call for raw095.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
W=/root/autodl-tmp/_wsjob
RT="$W/S1_qwen_probe_20261201"
ENV="$W/S1_fixed_reference_108_complete_20261205/code:$RT/compat:$RT/runtime"
RECEIPT=/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo/download_receipt_20261215.json
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
QPY=/root/autodl-tmp/envs/qwen-image21/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache"
export CUDA_CACHE_PATH="$PWD/.nv" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRI_RESIDENT_LOG="$PWD/glass/memory.jsonl"
unset PYTHONPATH
CUDA_VISIBLE_DEVICES="" "$PY" -Bu glass.py prepare
CMD=("$QPY" -Bu stream.py --run "$PWD/glass" --group C --limit 1 --model "$PWD/model" --model-receipt "$RECEIPT" --cap-gib 7.5)
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$ENV" "${CMD[@]}" --dry-run
if [[ "${1:-prepare}" == infer ]]; then
    exec 9>"$PWD/.gpu_slot.lock"
    flock -n 9
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
    if ((free < 8900)); then echo 'GPU slot busy' >&2; exit 2; fi
    PYTHONPATH="$ENV" "${CMD[@]}"
    CUDA_VISIBLE_DEVICES="" "$PY" -Bu glass.py finish
fi

