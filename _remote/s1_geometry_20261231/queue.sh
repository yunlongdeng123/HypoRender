#!/bin/bash
# One instance, one clock, no training beyond step 10000.
set -euo pipefail
cd "$(dirname "$0")"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export N=/root/autodl-tmp/_wsjob/s1_geometry_20261231
export P=/root/autodl-tmp/envs/hyporender-cpu/bin/python T=/root/autodl-tmp/envs/drivingeditor/bin/python
export CUDA_VISIBLE_DEVICES=''
export ACTUAL_GPU="$(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
[[ $ACTUAL_GPU == GPU-* && $ACTUAL_GPU != *$'\n'* ]]
[[ $EXPECTED_BOOT == "$(cat /proc/sys/kernel/random/boot_id)" ]]
q=$1
shift
[[ "$q" =~ ^q[0-9]+$ ]]
function check_space {
    date -u
    df -B1 -T / "$N"
    test "$(df -B1 --output=avail "$N"|tail -1)" -gt 20000000000
}
check_space
if [[ $# -gt 0 ]]; then
    "$P" -IBu sequence.py "$q" "$@"
fi
test "$(cat "$N/$q/done.exit")" = 0
check_space
if [[ ! -e "$N/delete_10k.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$T" -IBu deletion_check.py --gpu >"$N/delete_10k.log" 2>&1
    echo 0 >"$N/delete_10k.exit"
fi
for tag in S10 G10; do
    check_space
    if [[ ! -e "$N/editgeo/$tag/manifest.json" ]]; then
        CUDA_VISIBLE_DEVICES=0 "$T" -IBu editgeo_export.py "$tag" --gpu >>"$N/$q/$tag.log" 2>&1
    fi
done
check_space
"$P" -IBu finish.py "$q" "$EXPECTED_BOOT" --proof
