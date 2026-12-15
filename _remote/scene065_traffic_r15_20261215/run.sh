#!/usr/bin/env bash
# Reproduce the reviewed contract under a fresh run name.
set -euo pipefail
cd "$(dirname "$0")"
name=${1:?Usage: bash run.sh NAME}
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
out="runs/$name"
[[ ! -e "$out" ]] || { echo "Run exists: $out" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -pc 14,15 $$ >/dev/null
py=/root/autodl-tmp/envs/drivingeditor/bin/python
mkdir -p reports runs .tools
"$py" -B -m unittest discover -s tests -p 'test_*.py' -v
"$py" -B -m evaluation.run "$out"
"$py" -B -m evaluation.sensitivity "$out"
"$py" -B -m evaluation.verify "$out"
"$py" -B visualization/build.py "$out" reports/index.html
/root/miniconda3/bin/python -B tests/browser_check.py "$out" --receipt "$out/browser_check.json"
"$py" -B -m evaluation.receipt "$out"
