#!/bin/bash
# CPU-only preparation and optional isolated GPU batch. No invocation downloads models.
set -euo pipefail
cd "$(dirname "$0")"
W=/root/autodl-tmp/_wsjob
RT="$W/S1_qwen_probe_20261201"
P="$W/scene065_edit_20261213/metric/progressive"
MODEL=/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
QPY=/root/autodl-tmp/envs/qwen-image21/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache"
export CUDA_CACHE_PATH="$PWD/.nv"
unset PYTHONPATH
STAGE="${1:?choose prepare or infer}" BATCH="${2:-four}"
[[ "$BATCH" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]
DIR="$PWD/$BATCH"
CMD=("$QPY" -Bu "$P/tri_qwen_kernel.py" --run "$DIR" --group C --limit 199 --model "$MODEL" --model-receipt "$MODEL/download_receipt_20261215.json" --cap-gib 21)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRI_RESIDENT_LOG="$DIR/memory.jsonl"
ENV="$W/S1_fixed_reference_108_complete_20261205/code:$RT/compat:$RT/runtime"
case "$STAGE" in
prepare)
    export CUDA_VISIBLE_DEVICES=""
    "$PY" -Bu a17.py prepare "$BATCH" "${@:3}"
    PYTHONPATH="$ENV" "${CMD[@]}" --dry-run
    ;;
infer)
    test -s "$DIR/checks/C_dry_run.json"
    CUDA_VISIBLE_DEVICES="" "$PY" -Bu a17.py prepare "$BATCH" "${@:3}"
    exec 9>"$PWD/.qlook.lock"
    flock -n 9
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
    if ((free < 21900)); then echo "Qwen vehicle probe requires a free GPU slot" >&2; exit 2; fi
    PYTHONPATH="$ENV" "${CMD[@]}"
    CUDA_VISIBLE_DEVICES="" "$PY" -Bu a17.py finish "$BATCH"
    ;;
*) echo "choose prepare or infer" >&2;exit 2;;
esac
