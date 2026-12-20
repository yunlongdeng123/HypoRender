#!/usr/bin/env bash
# Explicit foreground entry. Never schedules a GPU or powers an instance.
set -euo pipefail
cd "$(dirname "$0")"
D=$PWD
J=$(dirname "$D")
F=$J/fullq
W=$(dirname "$J")
PY=/root/autodl-tmp/envs/drivingeditor/bin/python
QPY=/root/autodl-tmp/envs/qwen-image21/bin/python
RT=$W/S1_qwen_probe_20261201
export PYTHONPATH="$W/S1_fixed_reference_108_complete_20261205/code:$RT/compat:$RT/runtime"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$D" XDG_CACHE_HOME="$D/.cache" CUDA_CACHE_PATH="$D/.nv"
ulimit -c 0
stage=${1:-preflight}
if [[ $stage == preflight ]]; then
    export CUDA_VISIBLE_DEVICES=""
    "$PY" -Bu plan.py
    "$PY" -Bu plan.py probe
    "$PY" -Bu gate.py prepare probe
    "$PY" -Bu gate.py replay
    for arm in preview reference_only; do
        "$PY" -Bu gate.py build probe 1 "$arm"
        "$PY" -Bm motion_proj.worldsim_v9.reference_inference --run "$D/probe/$arm" --group C --limit 4 --dry-run
    done
    "$PY" -Bu downstream.py
    exec "$PY" -Bu test_gate.py
fi
[[ ${2:-} == --gpu && -c /dev/nvidia0 ]] || { echo "Manual GPU run required"; exit 2; }
case "$stage" in
  probe|reference_only|cold|policy) ;;
  short|episode) "$PY" -Bu unlock.py "$stage";;
  *) exit 2;;
esac
test -s preflight.json
test "$(findmnt -T /cloud/cloud-s3fs -no FSTYPE)" = fuse.s3fs
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
(( free >= 9800 )) || exit 3
exec 9>"$F/.gpu_slot.lock"
flock -n 9
cap=7.5
if ((free>=22800)); then cap=21; fi
receipt=/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo/download_receipt_20261215.json
sample(){
    local path="$1"
    export TRI_RESIDENT_LOG="$path/memory.jsonl"
    local args=(--run "$path" --model "$F/model" --model-receipt "$receipt" --group C --cap-gib "$cap" --limit 100)
    local engine=fresh.py
    if [[ ${CUTGATE_UNIQUE:-0} == 1 ]]; then engine=patch_unique.py; fi
    "$QPY" -Bu "$engine" "${args[@]}" --dry-run
    "$QPY" -Bu "$engine" "${args[@]}"
}
if [[ "$stage" == policy ]]; then
    "$PY" -Bu downstream.py --bind
    U=$J/uniad
    export PYTHONPATH="$U/mmdetection3d-1.0.0rc6:$U/repo"
    cd "$U/repo"
    exec "$U/venv/bin/python" -Bu "$D/downstream.py" --gpu
fi
if [[ "$stage" == cold ]]; then
    "$PY" -Bu cold.py prepare
    python3 -Bu "$F/stage.py" fixed shared
    sample "$D/cold"
    exec "$PY" -Bu cold.py verify
fi
if [[ "$stage" == reference_only ]]; then
    "$PY" -Bu gate.py build probe 1 reference_only
    python3 -Bu "$F/stage.py" fixed shared
    sample "$D/probe/reference_only"
    exec "$PY" -Bu gate.py finish probe 1 reference_only
fi
PYTHONPATH="" "$PY" -Bu plan.py "$stage" --render
frames=$("$PY" -Bc "from plan import STAGES; print(','.join(map(str,STAGES['$stage'])))")
"$PY" -Bu "$J/poseguide/guide.py" --frames "$frames"
"$PY" -Bu gate.py prepare "$stage"
if ! "$PY" -Bc "from plan import *; need(all((D/'$stage'/'prompts'/(stem(i)+'.json')).is_file() for i in STAGES['$stage']),'PE required')" 2>/dev/null; then
    python3 -Bu "$F/stage.py" fixed release
    python3 -Bu "$F/stage.py" pe
    "$QPY" -Bu rewrite.py "$stage" --gpu
    python3 -Bu "$F/stage.py" pe release
fi
max=${3:-3}
[[ "$max" =~ ^[1-9][0-9]*$ ]] || exit 2
for ((i=1;i<=max;i++)); do
    path=$(printf '%s/%s/try%02d' "$D" "$stage" "$i")
    if [[ ! -s "$path/decision.json" ]]; then
        "$PY" -Bu gate.py build "$stage" "$i"
        python3 -Bu "$F/stage.py" fixed shared
        sample "$path"
    fi
    "$PY" -Bu gate.py finish "$stage" "$i"
    if "$PY" -Bc "from plan import *; sys.exit(not read('$path/decision.json')['ready'])"; then
        "$PY" -Bu unlock.py check "$stage"
        exit 0
    fi
done
echo 'Unresolved frames remain quarantined. Inspect errors before extending the retry budget.' >&2
exit 5
