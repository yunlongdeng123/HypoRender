#!/usr/bin/env bash
# Launch a fresh private renderer on the existing scene-065 deployment.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
mkdir -p state
exec 8>state/launcher.lock
flock -n 8
server=${1:?new server name e.g. server11}
run=${2:?output directory name e.g. live11}
[[ $server =~ ^server[0-9]+$ && $run =~ ^[a-zA-Z0-9_]+$ ]]
test ! -e "state/$server"
test ! -e "state/$server.log"
../../uniad/venv/bin/python -B - <<'PY'
from pathlib import Path
import json
from slot import slot
rows=json.loads(Path('../../work/sd_live_native/base/rollout.json').read_bytes())['states']
requests=[dict(raw=i,actors=rows[i]['actors'],out=str(Path.cwd()/'state/four'/('raw%03d'%i))) for i in (0,10,25,50)]
p=Path('state/four.json')
if p.exists(): assert json.loads(p.read_bytes())==requests
else:p.write_text(json.dumps(requests))
slot(6)
PY
bash resident.sh "$PWD/state/$server" >"state/$server.log" 2>&1 &
pid=$!
for j in {1..500};do
  if [[ -f "state/$server/ready.json" ]];then break;fi
  kill -0 "$pid"
  sleep 1
done
test -f "state/$server/ready.json"
trap 'touch "state/$server/finish"' EXIT
bash queue.sh "$server" "$run"
../../uniad/venv/bin/python -B audit.py "$run"
touch "state/$server/finish"
wait "$pid"
