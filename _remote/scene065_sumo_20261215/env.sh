# Source from the root of the AutoDL job.
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.tools/full:$PWD"
export SUMO_HOME="$PWD/.tools/full/sumo"
export PATH="$SUMO_HOME/bin:/root/autodl-tmp/envs/drivingeditor/bin:$PATH"
taskset -pc 14,15 $$ >/dev/null
