#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/distill
bash teacher_stage.sh A01 --student-teacher
test -s /root/autodl-tmp/_wsjob/s1_surface_20261226/distill/A01/done.json

