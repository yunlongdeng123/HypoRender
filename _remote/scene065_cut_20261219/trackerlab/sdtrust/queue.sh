#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
server=${1:?specify the rendering worker directory}
run=${2:?specify an independent output directory}
[[ $server =~ ^server[0-9]+$ && $run =~ ^[a-zA-Z0-9_]+$ ]]
out="../../work/sdtrust/$run"
mkdir -p "$out"
exec 9>"$D/state/queue.lock"
flock -n 9
for i in {1..500};do
    test -e "state/$server/ready.json" && break
    sleep 1
done
test -e "state/$server/ready.json"
test ! -e "state/$server/exit.json"
# On restart, preserve completed episodes. Incomplete ones restart from their own history.
for k in baseline iso warm both;do
 if [[ -d "$out/$k" && ! -e "$out/$k/report.json" ]];then
    mv -- "$out/$k" "$out/${k}_interrupted_$(date +%s%N)"
 fi
done
exec bash ../diag/run.sh cuda sd ../sdtrust/feedback "$run" "$server" baseline iso warm both
