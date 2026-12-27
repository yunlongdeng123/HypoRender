#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
case "${1:-}" in
    cpu) export CUDA_VISIBLE_DEVICES='' ;;
    gpu) ;;
    *) echo 'Select cpu or gpu' >&2; exit 2 ;;
esac
U=/root/HypoRender/_remote/scene065_consistency_20261221/omni
echo "81fd353e0e5a8402bd5d98ac864b503a9e15e5f9ed0aceb081bb0a5f78e36327  $U/env.sh" | sha256sum -c -
source "$U/env.sh"
exec "$OMNI_PY" -u render960.py "$1"
