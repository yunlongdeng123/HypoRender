"""Verify the final GPU handoff without initiating new work or powering down."""
import sys, os, json, subprocess, hashlib, fcntl
from pathlib import Path
N=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
S=N/'scale25'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def main(boot):
    assert __debug__ and boot==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if not (S/'done.exit').is_file():return 'PENDING'
    if read(S/'done.exit')!=0:return 'FAILED'
    with (N/'sequence.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=read(S/'done.json')
        assert d['status']=='GPU_COMPLETE' and d['hardware']==read(S/'plan.json')['hardware'] and d['hardware']['boot']==boot
        assert d['step']==d['formal']['updates']==25000 and d['new_formal_updates']==15000
        assert d['checkpoint']==sha(N/'fit1/25000/complete_025000.pt')
        assert d['proof']==sha(S/'F25.json') and d['manifest']==sha(N/'F25/manifest.json')
        assert d['hardware']['decision']==sha(N/'probe_v3/decision.json')
        assert read(S/'F25.json')['views']==597 and read(S/'F25.json')['updates']==0
        assert not (S/'PAUSE_AFTER_STAGE').exists() and (N/'PAUSE_AFTER_STAGE').exists()
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        assert subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()==d['hardware']['gpu']
        parents=set()
        n=os.getpid()
        while n>0:
            parents.add(n)
            n=int((Path('/proc')/str(n)/'stat').read_text().rsplit(')',1)[-1].split()[1])
        for p in Path('/proc').glob('[0-9]*'):
            if int(p.name) in parents:continue
            try:name=(p/'comm').read_text().strip()
            except FileNotFoundError:continue
            if name not in ['sshd','supervisord','tini','sleep']:return 'CHECK_ACTIVITY'
            if name=='sleep' and (p/'stat').read_text().rsplit(')',1)[-1].split()[1]!='1':return 'CHECK_ACTIVITY'
        if any(Path('/var/spool/cron/crontabs').glob('*')):return 'CHECK_ACTIVITY'
        return 'VERIFIED'
if __name__=='__main__':print(main(sys.argv[1]))
