#!/usr/bin/env bash
# Run from the remote Linux checkout only. Reuse the verified UniAD venv there.
set -euo pipefail
cd "$(dirname "$0")"
[[ $PWD == /root/autodl-tmp/_wsjob/scene065_cut_20261219/trackerlab/vad ]]
test -x ../../uniad/venv/bin/python
findmnt -T "$PWD" -o TARGET,FSTYPE
df -h "$PWD"
fetch() {
    local path="$1" digest="$2" url="$3"
    if [[ ! -f "$path" ]]; then
        curl -fL --retry 2 -o "$path.part" "$url"
        echo "$digest  $path.part" | sha256sum --check
        mv "$path.part" "$path"
    fi
    echo "$digest  $path" | sha256sum --check
}
fetch launcher.tgz 9e5f35c76b9d825fd93626e25f29845b776de2930dc327ed4118287f85f62fbc \
    https://codeload.github.com/lllcccfff/policy-launcher/tar.gz/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95
fetch vadsrc.tgz 96c6cd94d5229a727fcfb4e6ddadab930ec6f463b64f5faf10cd073a20043331 \
    https://codeload.github.com/hustvl/VAD/tar.gz/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8
if [[ ! -d official ]]; then
    mkdir official
    tar -xzf launcher.tgz -C official --strip-components=1
fi
if [[ ! -L policy_launcher ]]; then ln -s official policy_launcher; fi
if [[ ! -d VAD ]]; then
    mkdir VAD
    tar -xzf vadsrc.tgz -C VAD --strip-components=1
fi
mkdir -p VAD/ckpts
fetch VAD/ckpts/VAD_base.pth 4086547b921fee23139b09f0b79fd53a8b66dd02dd791ea80454d8237cefe4c4 \
    'https://drive.usercontent.google.com/download?id=1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS&export=download&confirm=t'
test -f ../inputs.json
test -f ../../uniad/rear.json
test -f VAD/projects/configs/VAD/VAD_base_stage_2.py
test -f policy_launcher/vad/native_agent.py
