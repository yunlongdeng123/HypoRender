#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
W=/root/autodl-tmp/_wsjob
RT="$W/S1_qwen_probe_20261201"
P="$W/scene065_edit_20261213/metric/progressive"
MODEL="$PWD/model"
RECEIPT=/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo/download_receipt_20261215.json
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
QPY=/root/autodl-tmp/envs/qwen-image21/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache"
export CUDA_CACHE_PATH="$PWD/.nv"
unset PYTHONPATH
CASE="${1:?choose fixed or pe}"
[[ "$CASE" == "fixed" || "$CASE" == "pe" || "$CASE" == "anchor" ]]
DIR="$PWD/$CASE"
ENV="$W/S1_fixed_reference_108_complete_20261205/code:$RT/compat:$RT/runtime"
KERNEL="stream.py"
CAP=7.5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRI_RESIDENT_LOG="$DIR/memory.jsonl"
exec 9>"$PWD/.gpu_slot.lock"
flock -n 9
if [[ "$CASE" == pe ]]; then
    test -s verified.json
    PYTHONPATH="$ENV" "$QPY" -Bu prompts.py
fi
if [[ "$CASE" == anchor ]]; then
    KERNEL="anchor_stream.py"
    CUDA_VISIBLE_DEVICES="" "$PY" -Bu anchor.py prepare
else
    CUDA_VISIBLE_DEVICES="" "$PY" -Bu bound.py prepare "$CASE"
fi
CMD=("$QPY" -Bu "$KERNEL" --run "$DIR" --group C --limit 4 --model "$MODEL" --model-receipt "$RECEIPT" --cap-gib "$CAP")
PYTHONPATH="$ENV" "${CMD[@]}" --dry-run
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
if (( free < 9800 )); then echo "No available GPU slot" >&2; exit 2; fi
PYTHONPATH="$ENV" "${CMD[@]}"
if [[ "$CASE" == anchor ]]; then
    CUDA_VISIBLE_DEVICES="" "$PY" -Bu anchor.py finish
else
    CUDA_VISIBLE_DEVICES="" "$PY" -Bu bound.py finish "$CASE"
fi

