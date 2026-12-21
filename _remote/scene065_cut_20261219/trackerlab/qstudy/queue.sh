#!/usr/bin/env bash
# Manual front-only diagnostic. No auto-start, watcher, shutdown, or paid provisioning.
set -euo pipefail
cd "$(dirname "$0")"
J=$(cd ../.. && pwd)
PY="$J/uniad/venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset QSTUDY_WINDOW
ulimit -c 0
preflight() (
    export CUDA_VISIBLE_DEVICES=''
    test "$(findmnt -T /cloud/cloud-s3fs -no FSTYPE)" = fuse.s3fs
    "$PY" -B paired.py prepare
    "$PY" -B causal.py
    bash window_qwen.sh preflight
    "$PY" -B window.py preflight
    QSTUDY_WINDOW=1 "$PY" -B extend.py
    bash range_qwen.sh preflight
    "$PY" -B range_replay.py preflight
    "$PY" -B audit.py partial
)
if [[ $# -le 1 && ${1:-preflight} == preflight ]]; then preflight; exit; fi
[[ $# -eq 3 && $1 == --gpu && $2 =~ ^(image|window|distance)$ && $3 =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || exit 2
[[ -c /dev/nvidia0 && ! -e runs/$3 ]] || exit 3
phase=$2
label=$3
exec 7<../diag/gpu.lock
flock -n 7
export CUDA_VISIBLE_DEVICES=0
free_device() {
    local free
    free=$(nvidia-smi --query-gpu=memory.free -i 0 --format=csv,noheader,nounits)
    ((free >= $1)) || { echo "Need $1 MiB free. Found $free MiB." >&2; exit 4; }
}
slot() (
    exec 8<"$J/fullq/.gpu_slot.lock"
    flock -n 8
    free_device "$1"; shift
    "$@"
)
preflight
if [[ $phase != distance ]]; then
    slot 9800 "$PY" -Bu causal.py --gpu
    if [[ $phase == window ]]; then
        bash window_qwen.sh qwen --gpu 3
        bash window_qwen.sh admit
        slot 9800 "$PY" -Bu window.py --gpu
        export QSTUDY_WINDOW=1
    fi
    "$PY" -B extend.py
    for model in uniad vad sd; do
        slot 7600 bash ../diag/run.sh cuda "$model" ../qstudy/paired extended "$label"
    done
else
    bash range_qwen.sh capture --gpu
    bash range_qwen.sh qwen --gpu 3
    bash range_qwen.sh admit
    slot 9800 "$PY" -Bu range_replay.py recam --gpu
    for model in uniad vad sd; do
        slot 7600 bash ../diag/run.sh cuda "$model" ../qstudy/range_replay "$label"
    done
fi
"$PY" -B audit.py "$phase" "$label"
