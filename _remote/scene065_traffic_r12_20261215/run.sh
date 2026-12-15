#!/bin/bash
# Use one fresh run name per execution. Raw scene assets stay in sibling server jobs.
set -euo pipefail
cd "$(dirname "$0")"
name=${1:?Usage: bash run.sh NAME [CONFIG]}
config=${2:-scenarios/r12.json}
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
out=runs/$name
if [[ -e "$out" ]]; then echo "Run already exists: $out" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -pc 14,15 $$ >/dev/null
py=/root/autodl-tmp/envs/drivingeditor/bin/python
mkdir -p reports runs
"$py" -B -m unittest discover -s tests -p 'test_*.py' -v
"$py" -B -m evaluation.run "$out" --config "$config"
"$py" -B -m evaluation.verify "$out"
"$py" -B visualization/build.py "$out" reports/index.html
if [[ -x .tools/chromium ]]; then
    /root/miniconda3/bin/python -B tests/browser_check.py "$out" --receipt "$out/browser_check.json"
    cp "$out/browser_check.json" reports/browser_check.json
else
    echo 'Browser not provisioned. Run bash tests/browser_setup.sh and the browser check in README.md.'
fi
