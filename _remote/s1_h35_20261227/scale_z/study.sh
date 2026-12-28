#!/bin/bash
set -eu
cd /root/HypoRender/_remote/s1_h35_20261227
s=/root/autodl-tmp/_wsjob/s1_h35_20261227/scale_z
parent=$1;shift
for num in "$@";do
 d=$s/$num
 while ! test -s "$d/post.json";do
    if test -s "$s/$parent.exit";then exit 8;fi
    kill -0 "$(cat "$s/$parent.pid")" || exit 9
    sleep 30
 done
 test ! -e "$d/detail.log"
 echo $$ > "$d/detail.pid"
 bash scale_z/detail.sh "$num" >"$d/detail.log" 2>&1
done
date -u

