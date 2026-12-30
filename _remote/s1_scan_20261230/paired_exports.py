"""Run the fixed 14-vehicle edit plan with no optimization, one GPU process per checkpoint."""
from pathlib import Path
import os,subprocess,sys,fcntl,datetime,shutil,hashlib,json
HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
J=W/HERE.name
T=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(gpu=True):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert Path.cwd()==HERE
    free=min(shutil.disk_usage(p).free for p in ['/',J,HERE])
    assert free>15e9
    if gpu:
        assert os.environ['EXPECTED_BOOT']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()==read(J/'handoff_verified.json')['boot']
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        assert read(J/'STOP_AT_10000.json')['checkpoint']==read(J/'handoff_verified.json')['checkpoint']
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),free,flush=True)
def verify(t):
    p=J/'edits'/t/'manifest.json'
    d=read(p)
    assert d['model']==t and d['grid']==[960,640] and d['status']=='PASS'
    assert d['plan']==sha(HERE.parent/'s1_robust_20261230/edit_plan.json')
    keys=set()
    for r in d['rows']:
        keys.add((r['actor'],r['raw'],r['camera']))
        assert set(r['sha256'])=={'identity','delete','left','right'}
        for k,v in r['sha256'].items():
            path=p.parent/r['actor']/('%03d_%s'%(r['raw'],r['camera']))/(k+'.png')
            assert path.resolve().is_relative_to(p.parent) and sha(path)==v
    assert len(keys)==len(d['rows'])==210
    print('verified',t,sha(p),len(keys))
    return keys
def main(mode):
    gpu=mode=='--gpu'
    check(gpu)
    with (J/'edit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        keys=None
        for tag in ('S10','I10','Omni40'):
            args=['omni_edit.py'] if tag=='Omni40' else ['actor_edit.py',tag]
            print(tag,mode,sha(HERE/args[0]))
            if mode!='--hash':
                subprocess.run([T,'-IBu',*args,mode],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if gpu else ''),check=True)
            s=verify(tag)
            assert keys is None or keys==s
            keys=s
            check(gpu)
        print('PAIRED_EDITS_OK',mode,flush=True)
if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--gpu','--verify','--hash')
    main(sys.argv[1])
