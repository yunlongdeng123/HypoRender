#!/bin/bash
# Run only on the research host, in a fresh trackerlab/stp3 directory.
set -euo pipefail
cd "$(dirname "$0")"
PY=/root/autodl-tmp/envs/hyporender-cpu/bin/python
rev=69aabefd2610951d9e34238142776ed2228673be
id=1fPAzrgohTVeFfyXSUh5wUHB_US8v9HFa
if [[ ! -f upstream.tgz ]]; then
  curl -fsSL --max-filesize 3000000 "https://codeload.github.com/OpenDriveLab/ST-P3/tar.gz/$rev" -o upstream.tgz
fi
if [[ ! -f STP3_plan.ckpt ]]; then
  curl -fsSL --max-filesize 130000000 "https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t" -o STP3_plan.ckpt
fi
sha256sum -c <<'EOF'
4f61cb7b1cd3b5db91273750e3cb44c6ec8e440382cc1a987ae208580dc0c9f0  upstream.tgz
62de2739211dd0d591d125440db7969488b2304ae58531594f60fa47f7e424bd  STP3_plan.ckpt
EOF
if [[ ! -d official ]]; then
  mkdir official
  tar -xzf upstream.tgz --strip-components=1 -C official
fi
"$PY" - <<'PY'
from pathlib import Path
import tarfile
with tarfile.open('upstream.tgz') as archive:
    members=[f for f in archive if f.isfile() and f.name.endswith('.py')]
    assert members
    for f in members:
        assert archive.extractfile(f).read()==(Path('official')/f.name.split('/',1)[1]).read_bytes()
    print('Verified official Python files:',len(members))
PY
if [[ ! -d deps ]]; then
  "$PY" -m pip install --target deps --no-deps --no-compile --no-build-isolation -r deps.txt
fi
