#!/bin/bash
# CPU never acquires a GPU lease. GPU requests require an explicit mode and a fresh attempt.
set -euo pipefail
cd /root/HypoRender/_remote/s1_h35_20261227/init
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
unset PYTHONPATH PYTHONOPTIMIZE S1_INIT_LOCK S1_INIT_ACTION
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2 NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$#" -eq 1 && "$1" == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=''
  exec "$T" -Bu check_cpu.py
fi
if [[ "$#" -ne 3 || "$1" != gpu || ! "$3" =~ ^(smoke|formal|all)$ ]]; then
  echo 'Usage: bash run.sh cpu | bash run.sh gpu ATTEMPT smoke|formal|all' >&2
  exit 2
fi
unset CUDA_VISIBLE_DEVICES
test -c /dev/nvidia0
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)" -ge 23500
mem=$(cat /sys/fs/cgroup/memory.max)
test "$mem" = max || test "$mem" -ge 30000000000
export S1_INIT_ACTION="$3"
exec "$P" -Bu driver.py "$2" "$3"
