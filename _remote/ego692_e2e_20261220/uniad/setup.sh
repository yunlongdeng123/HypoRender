#!/bin/bash
# Reuse the isolated project runtime, leave its original code and data untouched.
set -euo pipefail
cd "$(dirname "$0")"
S=/root/autodl-tmp/_wsjob/scene065_cut_20261219/uniad
C=/cloud/cloud-s3fs/HypoRender-065-20261219/models/streetworld/uniad
test "$(findmnt -n -o FSTYPE -T /cloud/cloud-s3fs)" = fuse.s3fs
mkdir -p "$C" tmp
test -x "$(cat python.txt)"
verify(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }
src=3db8c2868818b388a9cdb24da8e57334030a96c16ad97c42b6432d62bfac7e6c
ck=0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990
verify "$src" "$S/source.tar.gz"
if ! test -e UniAD_SIM; then
  mkdir UniAD_SIM
  tar -xf "$S/source.tar.gz" -C UniAD_SIM --strip-components=1
  ln -s data_temp UniAD_SIM/data
fi
if ! test -e source.tgz; then
  curl -fsSL --retry 3 https://codeload.github.com/lllcccfff/policy-launcher/tar.gz/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95 -o source.tgz
fi
verify 9e5f35c76b9d825fd93626e25f29845b776de2930dc327ed4118287f85f62fbc source.tgz
if ! test -e policy_launcher; then
  mkdir policy_launcher
  tar -xf source.tgz -C policy_launcher --strip-components=1
fi
weight="$C/uniad_base_e2e-0ad0c2f5.pth"
if ! test -e "$weight"; then
  verify "$ck" "$S/u101.pth"
  cp -n "$S/u101.pth" "$weight"
fi
verify "$ck" "$weight"
mkdir -p UniAD_SIM/ckpts
if ! test -e UniAD_SIM/ckpts/uniad_base_e2e.pth; then
  ln -s "$weight" UniAD_SIM/ckpts/uniad_base_e2e.pth
fi
test "$(readlink -f UniAD_SIM/ckpts/uniad_base_e2e.pth)" = "$weight"
