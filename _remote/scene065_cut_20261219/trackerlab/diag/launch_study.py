"""No implicit GPU launch. Run stages explicitly, using a new target for each attempt."""
import sys, os, argparse, subprocess, time, json, shutil, fcntl
import concurrent.futures as cf
from pathlib import Path
from precheck import checks
from sweep import D, J, T, sha, read, NAMES, PHASES, write

def device():
    if not Path('/dev/nvidia0').is_char_device():raise SystemExit('No attached GPU; no experiments launched')
    cmd=['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits']
    uid,free=subprocess.check_output(cmd,text=True).strip().split(', ')
    assert uid.startswith('GPU-')
    return uid,int(free)

def jobs(phase):
    if phase=='prefix':return [('prefix',m) for m in NAMES]
    if phase=='pilot':return [('pilot',m) for m in NAMES]
    if phase=='image':return [('image',m) for m in NAMES]
    if phase=='render':return [('render','35k')]
    if phase=='range':return [('range',m) for m in NAMES]
    if phase=='log':return [('log',m) for m in NAMES]
    raise ValueError(phase)

def budget():
    root=Path('/sys/fs/cgroup')
    if (root/'memory.max').exists() and (root/'memory.max').read_text().strip()!='max':
        stat=dict(l.split() for l in (root/'memory.stat').read_text().splitlines())
        return (int((root/'memory.max').read_text())-int(stat['anon']))/2**30
    with open('/proc/meminfo') as f:
        return next(int(l.split()[1])/2**20 for l in f if l.startswith('MemAvailable:'))

def validated(stage,model,src,seal):
    result=read(src/'complete.json')
    assert result['phase']==stage and result['policy']==model and result['code']==seal['code']
    assert result['forwards']==seal['counts'][model][stage] and not result['closed_loop']
    assert result['weight']==seal['weights'][model]['sha256']
    assert result['peak_mib']<=7041 and result['peak_mib']>0
    if stage in ('pilot','image','prefix','range'):
        rows=result['observations']
        for x in rows:
            if model!='sd':
                assert x['prev_bev']==(x['mode']!='cold')
                assert x['temporal']['history']==(x['mode'] in ('warm','split','restore'))
            if model=='uniad' and (x['mode']=='restore' or x['name']=='copy'):
                a=next(t for t in rows if t['raw']==x['raw'] and t['mode']=='warm' and t['name'] in ('actual','origin'))
                u,v=a['a17']['query'],x['a17']['query']
                assert (u['within'],u['candidate_id'])==(v['within'],v['candidate_id'])
                if u['within']:assert abs(u['error_m']-v['error_m'])<.05
    if stage=='pilot':
        assert len(result['controls'])==3 and len(result['history'])==16
        assert result['history'][15]['a17']['hit']==(model=='sd')
        if model!='sd':assert all(len(x['encoder']['layers'])==6 for x in result['observations'])
    return result

def run(phase,root):
    assert __debug__ and phase in (*PHASES,'render','prefix')
    assert root.resolve().parent==D/'gpu' and D in root.resolve().parents
    uid,free=device()
    assert free>=9000 and budget()>=6 and shutil.disk_usage(D).free>3*2**30
    seal=read(D/'precheck.json')
    assert checks()==seal
    root.mkdir(parents=True,exist_ok=True)
    journal=root/'jobs'
    journal.mkdir(exist_ok=True)
    lock=(D/'gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if phase!='pilot':
        for m in NAMES:validated('pilot',m,root/'pilot'/m,seal)
    if phase in ('render','range','log','prefix'):
        for m in NAMES:validated('image',m,root/'image'/m,seal)
    if phase=='range':
        ready=read(D/'range_ready.json')
        assert ready['rendered'] and ready['origin_bgr_verified']==4 and len(ready['rows'])==32
        for row in ready['rows']:
            for v in row['variant']['views'].values():assert sha(J/v['path'])==v['sha256']
    if phase=='render':
        pin=D/'range_contract.json'
        binding=dict(seal=sha(D/'precheck.json'),sensor=sha(J/'sensor/service.py'),plan=sha(D/'range_probe.json'))
        if pin.exists():assert read(pin)==binding
        else:
            assert not (D/'range_renders').exists()
            write(pin,binding)
        assert not (D/'range_ready.json').exists()
    def task(pair):
        step,name=pair
        dest=root/step/name
        if (dest/'complete.json').exists() and phase!='render':
            validated(step,name,dest,seal)
            return
        if dest.exists():raise FileExistsError('Retain partial results. Use a fresh run ID: '+str(dest))
        if step=='render':
            cmd=[sys.executable,'-B',str(D/'range_probe.py'),'--render']
        else:
            cmd=['bash',str(D/'run.sh'),'cuda',name,('prefix' if phase=='prefix' else 'sweep'),step,str(dest)]
        log=journal/(step+'_'+name+'_'+str(time.time_ns())+'.log')
        with log.open('x') as f:
            print('start',step,name,log,flush=True)
            subprocess.run(cmd,cwd=T,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=f,stderr=subprocess.STDOUT,check=True)
        if step=='render':
            assert read(D/'range_ready.json')['origin_bgr_verified']==4
        else:validated(step,name,dest,seal)
        print('verified',step,name,flush=True)
    todo=jobs(phase)
    while todo:
        now,free=device()
        assert now==uid and free>=9000 and budget()>=6
        concurrent=2 if free>=19000 and budget()>=15 else 1
        with cf.ThreadPoolExecutor(max_workers=concurrent) as pool:
            list(pool.map(task,todo[:concurrent]))
        todo=todo[concurrent:]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=[*PHASES,'render','prefix'])
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    assert a.run_id.replace('-','').replace('_','').isalnum()
    run(a.phase,D/'gpu'/a.run_id)
