#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
py=/root/autodl-tmp/envs/drivingeditor/bin/python
target=$PWD/.algs
mkdir -p "$target/yolox/tracker"
export PYTHONPATH="$target"
pipadd(){
    PYTHONPATH="$target:$PWD/../uniad/venv/lib/python3.9/site-packages" "$py" -m pip install --disable-pip-version-check --target "$target" --no-build-isolation --no-deps -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple "$@"
}
"$py" -c 'import Cython,filterpy,lap' || pipadd Cython==0.29.37 filterpy==1.4.5 lap==0.5.12
"$py" -c 'import cython_bbox' || pipadd cython-bbox==0.1.5
for f in matching byte_tracker basetrack kalman_filter; do
    curl -fLsS --retry 3 --max-time 35 "https://raw.githubusercontent.com/FoundationVision/ByteTrack/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99/yolox/tracker/$f.py" -o "$target/yolox/tracker/$f.py"
done
curl -fLsS --retry 3 --max-time 35 "https://raw.githubusercontent.com/abewley/sort/2236dff5019565958b84df7d871d41cc1db58ac7/sort.py" -o "$target/sort.py"
(cd "$target"; sha256sum sort.py yolox/tracker/*.py)
