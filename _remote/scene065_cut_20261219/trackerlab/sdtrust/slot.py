"""Use the low-memory sampling portion only, without changing any other process."""
import os,time,subprocess
from pathlib import Path
D=Path(__file__).resolve().parent
def slot(limit=11):
    stamp=D.parents[2]/'scene692_rebuild/repair692/qwen_progress.json'
    end=time.monotonic()+160
    while time.monotonic()<end:
        rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
        info={int(i):int(n) for i,n in (s.split(',') for s in rows.splitlines())}
        known=True; q=False
        for pid,mb in info.items():
            try:b=Path('/proc/%d/cmdline'%pid).read_bytes().replace(b'\0',b' ')
            except FileNotFoundError:known=False;continue
            if b'qwen692.py formal' in b:
                known=known and mb<=16100 and stamp.exists() and .1<time.time()-stamp.stat().st_mtime<limit
                q=True
            elif pid!=os.getpid() and b'sdtrust/resident.py' not in b and b'sdtrust/feedback.py' not in b:
                known=False
        if known and sum(info.values())<18900:return
        time.sleep(.5)
    raise RuntimeError('unknown workload, or no fresh low-memory interval')
