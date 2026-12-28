#!/bin/bash
# CPU only. No GPU lease, no writes to original runtimes or checkpoints.
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227/coord/guard
unset PYTHONPATH PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MALLOC_ARENA_MAX=2
T=/root/autodl-tmp/envs/drivingeditor/bin/python
case "${1:-}" in
  reference)
    shift
    test "$#" = 0
    if [[ -e /root/autodl-tmp/_wsjob/s1_h35_20261227/coord/guard/D02/manifest.json ]];then
      "$T" -Bu verify_mask.py D02
    else
      "$T" -Bu prepare.py reference
    fi
    exec "$T" -Bu guard_test.py
    ;;
  cpu) shift;test "$#" = 0;exec "$T" -Bu guard_test.py;;
  corrected) shift;exec "$T" -Bu prepare.py corrected "$@";;
  verify) shift;exec "$T" -Bu verify_mask.py "$@";;
  eval) shift;exec "$T" -Bu global_eval.py "$@";;
  *) echo 'Usage: bash run_guard.sh reference|cpu|corrected [--label NAME --checkpoint PATH]|verify LABEL|eval TAG...' >&2;exit 2;;
esac
