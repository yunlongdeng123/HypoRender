#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
name=${1:?Usage: bash run.sh NAME}
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
out="runs/$name"
[[ ! -e "$out" ]] || { echo "Existing run: $out" >&2; exit 2; }
source env.sh
mkdir -p reports runs .tools
bash setup.sh
python -B -m unittest discover -s tests -p 'test_*.py' -v
python -B -m evaluation.run "$out"
python -B -m evaluation.check_fcd "$out"
python -B -m evaluation.verify "$out"
python -B visualization/build.py "$out" reports/index.html
/root/miniconda3/bin/python -B tests/browser_check.py "$out" --receipt "$out/browser_check.json"
python -B -m evaluation.receipt "$out"
