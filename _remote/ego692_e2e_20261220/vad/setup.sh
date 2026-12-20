#!/bin/bash
# Prepare on Youyun. Never copy weights, images or environments to a workstation.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
u=/cloud/cloud-s3fs/HypoRender-065-20261219/models/streetworld/vad
[ "$(findmnt -no FSTYPE -T /cloud/cloud-s3fs)" = fuse.s3fs ]
[ -x "$(cat python.txt)" ]
mkdir -p vendor "$u"
verify() { printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }
src() {
    local repo=$1 pin=$2 pkg=$3 sha=$4 dst=$5
    if [ ! -e "vendor/$pkg" ]; then
        curl -fLSs --max-time 120 --retry 2 "https://codeload.github.com/$repo/tar.gz/$pin" -o "vendor/$pkg"
    fi
    verify "$sha" "vendor/$pkg"
    if [ ! -e "vendor/$dst" ]; then
        mkdir -p "vendor/$dst"
        tar -xzf "vendor/$pkg" -C "vendor/$dst" --strip-components=1
    fi
    "$(cat python.txt)" - "vendor/$pkg" "vendor/$dst" <<'PY'
import hashlib, sys, tarfile
from pathlib import Path
with tarfile.open(sys.argv[1]) as tf:
    for m in tf.getmembers():
        if m.isfile():
            path = Path(sys.argv[2], *Path(m.name).parts[1:])
            if path.read_bytes()!=tf.extractfile(m).read(): raise RuntimeError(str(path))
PY
}
src lllcccfff/policy-launcher fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95 pl.tar.gz 9e5f35c76b9d825fd93626e25f29845b776de2930dc327ed4118287f85f62fbc policy_launcher
src hustvl/VAD 1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8 vad.tar.gz 96c6cd94d5229a727fcfb4e6ddadab930ec6f463b64f5faf10cd073a20043331 VAD
digest=4086547b921fee23139b09f0b79fd53a8b66dd02dd791ea80454d8237cefe4c4
dest="$u/VAD_base.pth"
if [ ! -f "$dest" ]; then
    temp="$(mktemp VAD_base.tmp.XXXXXX)"
    trap 'rm -f -- "$temp"' EXIT
    curl -LfSs --max-time 480 --retry 2 'https://drive.usercontent.google.com/download?id=1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS&export=download&confirm=t' -o "$temp"
    verify "$digest" "$temp"
    [ "$(findmnt -no FSTYPE -T "$u")" = fuse.s3fs ]
    cp -n "$temp" "$dest"
fi
verify "$digest" "$dest"
mkdir -p vendor/VAD/ckpts
link=vendor/VAD/ckpts/VAD_base.pth
[ -L "$link" ] || ln -s "$dest" "$link"
[ "$(readlink -f "$link")" = "$dest" ]
