# Source this environment before launching the OmniRe renderer (does not set CUDA_VISIBLE_DEVICES).
export OMNI_RUNTIME=/root/autodl-tmp/_wsjob/scene065_consistency_20261221/omni/runtime
export OMNI_ROOT="${OMNI_RUNTIME%/runtime}"
export OMNI_BASE=/root/autodl-tmp/envs/drivingeditor
export OMNI_PY="$OMNI_BASE/bin/python"
export OMNI_VENDOR="$OMNI_RUNTIME/vendor/drivestudio"
export HOME="$OMNI_RUNTIME/home" TMPDIR="$OMNI_RUNTIME/tmp" XDG_CACHE_HOME="$OMNI_RUNTIME/cache"
export PIP_CONFIG_FILE=/dev/null PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TORCH_HOME="$OMNI_ROOT/metric_cache" TORCH_EXTENSIONS_DIR="$OMNI_RUNTIME/torch_extensions"
export CUDA_HOME=/root/autodl-tmp/_wsjob/scene065_cut_20261219/trackerlab/sparsedrive/cuda
export CUDA_CACHE_PATH="$OMNI_RUNTIME/cache/cuda"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PATH="$OMNI_BASE/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$OMNI_BASE/lib/python3.9/site-packages/torch/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$OMNI_VENDOR:$OMNI_RUNTIME/packages:$OMNI_ROOT/legacy_deps:$OMNI_ROOT/legacy_deps/lib/python3.9/site-packages:$OMNI_ROOT/legacy_deps/site-packages"
