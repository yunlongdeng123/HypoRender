#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
D="$PWD"
T="$(cd .. && pwd)"
U="$(cd ../../uniad && pwd)"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
PY=/root/autodl-tmp/envs/hyporender-cpu/bin/python
ticket="$1"
shift
[[ "$ticket" =~ ^[a-zA-Z0-9_]+$ ]]
mkdir "$D/$ticket"
R="$D/$ticket"
test -c /dev/nvidia0
"$PY" "$T/preflight.py"
for trial in "$@"; do
    nvidia-smi -i 0 --query-gpu=memory.used,memory.free,uuid --format=csv
    echo "$(date -u +%FT%TZ) start $trial"
    export RECEIPT="$R/$trial.json"
    case "$trial" in
    3_probe|6_probe|3_sequence)
        cd "$T/stp3"
        target="cuda_original_actual_$trial.json"
        test ! -e "$target"
        "$PY" -u -W ignore::SyntaxWarning "$D/limited.py" run.py --device cuda --batch original --arm actual --phase "${trial#*_}" --cams "${trial%_*}"
        "$PY" score.py "$target"
        "$PY" diagnose.py "$target"
        ;;
    actual|nine|clean)
        cd "$T/vad"
        test ! -e "out/$trial.json"
        (
          export OMP_NUM_THREADS=1 MPLCONFIGDIR="$PWD/scratch" NUMBA_CACHE_DIR="$PWD/scratch" XDG_CACHE_HOME="$PWD/scratch"
          export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$PWD/VAD:$PWD"
          "$U/venv/bin/python" -Bu "$D/limited.py" bridge.py gpu "$trial"
        )
        ;;
    *) exit 2;;
    esac
done
