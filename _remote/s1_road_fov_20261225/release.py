"""Final checks only. The local controller requests normal shutdown through CompShare."""
from isolate import *
import time,fcntl

def check(name):
    root,r=setup(name)
    job=root/'job'
    assert (root/'worker.exit').read_text().strip()=='0'
    spec=read(job/'complete.json')
    assert spec['hardware']==read(job/'identity.json')
    assert spec['training_updates']==5000 and spec['evaluation']['views']==117
    assert spec['sha256']==sha(Path(spec['checkpoint']))
    manifest=job/'holdout/manifest.json'
    assert sha(manifest)==spec['evaluation']['sha256']
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert boot==spec['hardware']['boot']
    assert subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader'],text=True).strip()==spec['hardware']['gpu']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    for key in ['atq','crontab']:
        if shutil.which(key):
            cmd=[key]+(['-l'] if key=='crontab' else [])
            lines=subprocess.run(cmd,capture_output=True,text=True).stdout.splitlines()
            if any(s.strip() and not s.lstrip().startswith('#') for s in lines):raise RuntimeError(key)
    own=set()
    pid=os.getpid()
    while pid>1:
        own.add(pid);pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
    others=[]
    for process in Path('/proc').glob('[0-9]*'):
        if int(process.name) in own:continue
        try:
            comm=(process/'comm').read_text().strip()
            stat=(process/'stat').read_text().split(') ')[1].split()
        except FileNotFoundError:continue
        if comm in ('tini','sshd','supervisord','jupyter-lab','filebrowser') or stat[0]=='Z':continue
        if comm=='bash' and int(stat[1])<100 and int(process.name)<100:continue
        if comm=='sleep' and stat[1]=='1' and int(process.name)<100:continue
        others.append([int(process.name),comm])
    if others:raise RuntimeError(others)
    with L.LOCK.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=dict(checked_at=time.time(),boot=boot,gpu=spec['hardware']['gpu'],active=others,checkpoint=spec['sha256'],worker=sha(job/'complete.json'))
        save(root/'release.json',receipt)
        os.sync()
        print('OK',boot,spec['sha256'])

if __name__=='__main__':check(sys.argv[1])
