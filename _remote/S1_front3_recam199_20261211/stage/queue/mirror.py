"""Mirror small live receipts from the GPU dispatcher into the local report input."""

import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import subprocess
import time


STAGE = Path(__file__).resolve().parents[1]
NAME = STAGE.parent.name
DEST = STAGE / "report/input_state.json"
MEDIA = Path("D:/worldsim_artifacts") / NAME
SSH = ["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=9","-o","ServerAliveInterval=12","wm-vgpu-1011"]
REMOTE = """
from pathlib import Path
import json
root=Path('/root/autodl-tmp/_wsjob/S1_front3_recam199_20261211')
state=json.loads((root/'state.json').read_bytes())
if (root/'recam/cpu_state.json').exists():
    state['recam_cpu']=json.loads((root/'recam/cpu_state.json').read_bytes())
for job,v in state['jobs'].items():
    if v['status']=='complete':
        rec=json.loads((root/v['receipt']['path']).read_bytes())
        v['result']={k:r for k,r in rec.items() if isinstance(r,(bool,int,float,str)) and len(str(r))<300}
active=state.get('active')
if active:
    log=root/state['jobs'][active]['attempt']/'run.log'
    if log.is_file():
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-2500))
            lines=f.read().decode(errors='replace').splitlines()
        if lines: state['last_worker_line']=lines[-1][-340:]
print(json.dumps(state,ensure_ascii=True))
"""


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp,path)


def once():
    proc=subprocess.run([*SSH,"/usr/bin/python3 -"],input=REMOTE.encode("ascii"),capture_output=True,timeout=35)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-350:])
    status=json.loads(proc.stdout)
    assert status["selected_step"]==35000 and status["power_policy"]=="KEEP_ON"
    status["d_root"]=str(MEDIA)
    status["observed_at_sgt"]=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    write(DEST,(json.dumps(status,ensure_ascii=False,indent=2)+"\n").encode("utf8"))
    return status


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--watch",action="store_true")
    args=cli.parse_args()
    if args.watch:
        import msvcrt
        MEDIA.mkdir(parents=True,exist_ok=True)
        lock=(MEDIA/"state_mirror.lock").open("a+b")
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    while True:
        try:
            s=once()
            print(s["observed_at_sgt"],s["phase"],s["active"],flush=True)
            if not args.watch or s["phase"]=="gpu_routes_complete":
                break
        except (ValueError,OSError,subprocess.SubprocessError,RuntimeError) as exc:
            if not args.watch: raise
            print(str(exc),flush=True)
        time.sleep(45)
