#!/usr/bin/env bash
# Run from a new checkout on the project GPU server only. No global installs.
set -euo pipefail
cd "$(dirname "$0")"
U="$PWD"
BASE="${BASE_PYTHON:-/root/autodl-tmp/envs/drivingeditor/bin/python}"
test "$("$BASE" -B -c 'import sys;print(sys.version_info[:2])')" = '(3, 9)'
test ! -e venv || { echo 'venv exists; use another directory for a clean build' >&2; exit 2; }
mkdir -p tmp cache
export TMPDIR="$U/tmp" PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$U/cache" PIP_DISABLE_PIP_VERSION_CHECK=1
fetch(){
    local url="$1" name="$2" hash="$3"
    if [[ ! -f "$name" ]]; then
        curl -fsSL --retry 4 "$url" -o "$name.partial"
        printf '%s  %s\n' "$hash" "$name.partial" | sha256sum -c -
        mv -n "$name.partial" "$name"
    fi
    printf '%s  %s\n' "$hash" "$name" | sha256sum -c -
}
fetch https://codeload.github.com/hyzhou404/UniAD_SIM/tar.gz/5fb279e39912a5ac7f58e00d56b065cadcd0a749 source.tar.gz 3db8c2868818b388a9cdb24da8e57334030a96c16ad97c42b6432d62bfac7e6c
fetch https://codeload.github.com/open-mmlab/mmdetection3d/tar.gz/refs/tags/v1.0.0rc6 mmd3.tgz 892a61379630d79ec19f12cb45f3267d6c76bb8ffc520d5fe5f53c87d97df3ee
fetch https://github.com/OpenDriveLab/UniAD/releases/download/v1.0/uniad_base_e2e.pth u.pth 6ff75dfae3a7aaa036e474cdf308ed8190d89dcb09445d9d63efb1931da1eee9
fetch https://github.com/OpenDriveLab/UniAD/releases/download/v1.0.1/uniad_base_e2e.pth u101.pth 0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990
fetch https://download.pytorch.org/whl/cu118/torch-2.1.0%2Bcu118-cp39-cp39-linux_x86_64.whl torch-2.1.0+cu118-cp39-cp39-linux_x86_64.whl 8ecf52ba49cfd3b7303d4e57e7b5c2106b77dbc9bdeaf880870162138bc70e18
fetch https://download.pytorch.org/whl/cu118/torchvision-0.16.0%2Bcu118-cp39-cp39-linux_x86_64.whl torchvision-0.16.0+cu118-cp39-cp39-linux_x86_64.whl e131aa4fa7f46a37f93a97c659b2b23292754274ff51bea757c7a41cddae8d03
fetch https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/mmcv_full-1.7.2-cp39-cp39-manylinux1_x86_64.whl mmcv_full-1.7.2-cp39-cp39-manylinux1_x86_64.whl afbaf23b4d36b6766f4e10c202ef13277160a1db110a7f84ef745da88d1005fd
mkdir repo
tar zxf source.tar.gz -C repo --strip-components=1
ln -s data_temp repo/data
tar zxf mmd3.tgz
# Local patch-level admission, MMCV 1.7.2 provides a Torch 2.1 / CUDA 11.8 wheel.
sed -i "s/mmcv_maximum_version = '1.7.0'/mmcv_maximum_version = '1.7.2'/" mmdetection3d-1.0.0rc6/mmdet3d/__init__.py
"$BASE" -m venv --system-site-packages venv
venv/bin/python -m pip install --no-cache-dir --no-deps --index-url "${PIP_SOURCE:-https://pypi.tuna.tsinghua.edu.cn/simple}" \
  torch-2.1.0+cu118-cp39-cp39-linux_x86_64.whl torchvision-0.16.0+cu118-cp39-cp39-linux_x86_64.whl \
  mmcv_full-1.7.2-cp39-cp39-manylinux1_x86_64.whl mmdet==2.28.2 mmsegmentation==0.30.0 \
  matplotlib==3.7.5 torchmetrics==0.2.0 pytorch-lightning==1.2.5 pyDeprecate==0.16.0 \
  casadi==3.6.7 nuscenes-devkit==1.1.11 lyft-dataset-sdk==0.0.8 motmetrics==1.4.0 \
  numba==0.59.1 llvmlite==0.42.0 pyarrow==14.0.2 pyproj==3.6.1 \
  cachetools==6.2.6 commonroad-vehicle-models==3.0.2 descartes==1.1.0 einops==0.4.1 \
  fire==0.7.1 future==1.0.0 lightning-utilities==0.11.9 lxml==6.2.1 networkx==2.8.8 \
  prettytable==3.16.0 protobuf==3.20.3 py-cpuinfo==9.0.0 pybind11==3.1.0 pyntcloud==0.3.1 \
  pyrsistent==0.20.0 PyWavelets==1.6.0 Shapely==1.8.5.post1 tensorboard==2.17.1 \
  tensorboard-plugin-wit==1.8.1 terminaltables==3.1.10 trimesh==3.23.5 xmltodict==1.0.6 \
  xtcocotools==1.14.3 yapf==0.40.1
