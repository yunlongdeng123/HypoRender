#!/usr/bin/env bash
# No scheduling or power control. Each call is foreground and fail-closed.
set -euo pipefail
cd "$(dirname "$0")"
D=$PWD
J=$(dirname "$(dirname "$D")")
F=$J/fullq
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
R=$D/window_source.py
export PYTHONPATH= PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$D" XDG_CACHE_HOME="$D/.window_cache" CUDA_CACHE_PATH="$D/.window_nv"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -c 0
case "${1:-preflight}" in
    preflight) export CUDA_VISIBLE_DEVICES=""; exec "$PY" -Bu "$R" preflight ;;
    admit) export CUDA_VISIBLE_DEVICES=""; exec "$PY" -Bu "$R" admit ;;
    capture|qwen) ;;
    *) exit 2 ;;
esac
[[ ${2:-} == --gpu && -c /dev/nvidia0 ]] || { echo 'Manual GPU call required' >&2; exit 2; }
test "$(findmnt -T /cloud/cloud-s3fs -no FSTYPE)" = fuse.s3fs
test -s "$D/window_source.json"
export HF_HOME="$D/.window_cache/hf" TRITON_CACHE_DIR="$D/.window_cache/triton"
exec 9<"$F/.gpu_slot.lock"
flock -n 9
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
((free >= 9800)) || exit 3
if [[ $1 == capture ]]; then
    exec "$PY" -Bu "$R" capture --gpu
fi
if [[ ! -s "$D/window_captured.json" ]]; then
    "$PY" -Bu "$R" capture --gpu
fi
test -s "$D/window_captured.json"
max=${3:-3}
[[ $max =~ ^[1-9][0-9]*$ ]] || exit 2
cap=7.5
if (( free >= 22800 )); then cap=21; fi
exec "$PY" -Bu "$R" qwen --gpu --cap "$cap" --max-attempts "$max"
