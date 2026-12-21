"""Read only a compact status snapshot from the one remote 692 job."""
import argparse
import json
import subprocess
import time
from pathlib import Path

DEST=Path(__file__).resolve().parent
EXPECTED='079bced7ea3f07f6552a300a668bc20e998e22d3d251e9e4da5a2e3d2d42261d'
TARGET='job-20261221T151810Z-scene692-full-repair'
ROOT='/root/autodl-tmp/_wsjob/scene692_rebuild/repair692'
PY='/root/autodl-tmp/envs/hyporender-cpu/bin/python'


def update():
    args=['ssh','-n','-o','BatchMode=yes','-o','ConnectTimeout=12','yunzhisuan',
          PY,'-B',ROOT+'/status692.py']
    out=subprocess.check_output(args,timeout=30)
    if len(out)>65536:
        raise ValueError('unexpected size')
    data=json.loads(out)
    if data['job']!=TARGET or data['plan']!=EXPECTED:
        raise ValueError('unexpected queue')
    report='window.S692='+json.dumps(data,ensure_ascii=True,allow_nan=False)+';\n'
    tmp=DEST/'repair_state.tmp'
    tmp.write_bytes(report.encode())
    tmp.replace(DEST/'repair_state.js')
    print(data['updated'],data['phase'],data.get('stage'),data['native'],data['qwen'],data['recam'],flush=True)
    return (data['phase'] in ('failed','complete','quality_rejected') or data['exit_code'] is not None)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--watch',action='store_true')
    cfg=cli.parse_args()
    fails=0
    end=time.monotonic()+36*3600
    while time.monotonic()<end:
        try:
            if update():break
            fails=0
        except (OSError,subprocess.SubprocessError,json.JSONDecodeError):
            fails+=1
            if not cfg.watch or fails>12:raise
        if not cfg.watch:break
        time.sleep(150)
