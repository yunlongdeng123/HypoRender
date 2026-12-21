"""Audited 692 commissioning, no automatic launch or power management."""
import os, sys, json, subprocess as sp, fcntl, argparse, hashlib, time, shutil, math
from pathlib import Path
B=Path(__file__).resolve().parent
PY=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
ROOT=B/'runs'

def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def manifest():
    paths=['sensors.py','rolling.py','tracks.py','initialize.py','network.py','train.py','launch.py',
        'preflight.py','sensors.json','rolling.json','motion.npz','motion.json','init_all.json','prepared/seed.npz',
        'facade.py','facade_all.json','prepared/facade.npy','pose/poses.npz','pose/rig.npz','pose/verified.json','pose/rig.py','pose/fit_pose.py','pose/detect.py','pose/audit.py',
        'pose/prepare_actor.py']
    files={k:sha(B/k) for k in paths}
    lib=PY.parent.parent/'lib/python3.9/site-packages/diff_gaussian_rasterization'
    for k in ['__init__.py','_C.cpython-39-x86_64-linux-gnu.so']:
        files['rasterizer/'+k]=sha(lib/k)
    init=read(B/'init_all.json')
    assert read(B/'facade_all.json')['sha']==files['prepared/facade.npy']
    assert init['seed_sha256']==files['prepared/seed.npz']
    assert sorted(r['n'] for r in init['samples'])==list(range(198))
    for r in init['samples']:
        stage='holdout' if r['n']%5==4 else 'train'
        assert sha(B/'prepared'/stage/('%03d.npz'%r['n']))==r['packet']
    return dict(files=files,binding=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())

def write(p,data):
    tmp=p.with_suffix('.writing')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)

def run(folder,name,key,phase,ck=None,replay=False,ev=None,prefix=None):
    out=folder/name
    cmd=[str(PY),'-Bu',str(B/'train.py'),str(out),'--phase',phase,'--binding',key]
    if ck:cmd+=['--resume',str(ck)]
    if replay:cmd+=['--replay']
    if ev:cmd+=['--evaluation',ev]
    if prefix is not None:write(folder/(name+'.prefix.json'),prefix)
    print(name,flush=True)
    with (folder/(name+'.log')).open('x') as log:
        sp.run(cmd,cwd=B,stdout=log,stderr=sp.STDOUT,check=True,env=dict(os.environ,
            SCENE692_BINDING=key,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1'))
    if ev:
        check=read(out/(ev+'.json'))
        assert len(check)=={'clip':51,'validation':117,'four':12,'handoff':12}[ev]
        if ev!='validation':
            from PIL import Image
            for group in (['handoff','clip'] if ev=='clip' else [ev]):
                rows=read(out/(group+'.json'))
                assert len(rows)==(51 if group=='clip' else 12)
                assert len(set(row['comparison'] for row in rows))==len(rows)
                for row in rows:
                    with Image.open(out/row['comparison']) as im:
                        assert im.size==(1440,320)
                        im.verify()
        return check
    receipt=read(out/'finished.json')
    assert receipt['binding']==key and receipt['phase']==phase
    rows=[json.loads(x) for x in (out/'trace.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(receipt['initial']+1,receipt['final']+1))
    if not replay:
        end=out/'final.pt'
        assert sha(end)==read(end.with_suffix('.json'))['sha']
        assert len(read(out/'four.json'))==12
    for row in rows:
        assert row['raw']%5!=4 and row['cuda_ms']>0 and row['peak_mib']>0 and math.isfinite(row['norm'])
    return rows

def ledger(rows):
    assert len(rows)>=477 and [r['step'] for r in rows]==list(range(1,len(rows)+1))
    for i in range(0,len(rows)-476,477):
        assert len(set((r['raw'],r['cam']) for r in rows[i:i+477]))==477
    assert all(any(r['cam']==c and r['ped_norm']>0 for r in rows) for c in [0,1])
    return dict(steps=len(rows),person_updates=sum(r['person'] is not None for r in rows),
        seconds=sum(r['cuda_ms']/1000 for r in rows),peak_mib=max(r['peak_mib'] for r in rows))

def main():
    if not __debug__:raise RuntimeError('assertions required')
    ap=argparse.ArgumentParser()
    ap.add_argument('--execute',choices=['smoke','5k','clip','validation'])
    ap.add_argument('--folder',help='timestamp directory under runs')
    ap.add_argument('--recover',action='store_true',help='retry interrupted formal work in a fresh subdirectory')
    a=ap.parse_args()
    check=read(B/'cpu.json')
    key=manifest()['binding']
    assert check['binding']==key and check['verified']
    if not a.execute:
        print('CPU verified. No GPU launch.',key)
        return
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=sp.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        assert len(gpu)==1 and int(gpu[0].split(',')[-1])>=13000
        assert shutil.disk_usage(B).free>=12000000000
        cap=Path('/sys/fs/cgroup/memory.max')
        if cap.is_file() and cap.read_text().strip()!='max':assert int(cap.read_text())>=10*2**30
        if a.execute=='smoke':
            assert not a.folder and not a.recover
            folder=ROOT/str(time.time_ns())
            folder.mkdir()
            print('folder',folder.name,flush=True)
            x=run(folder,'smoke',key,'smoke')
            stats=ledger(x)
            assert stats['seconds']>=600
            y=run(folder,'cold',key,'smoke',folder/'smoke/keep_200.pt',True)
            assert len(y)==12 and len(read(folder/'cold/handoff.json'))==12
            errors=[]
            for l,r in zip(x[200:212],y):
                assert all(l[k]==r[k] for k in ('step','raw','cam','ped_pixels'))
                errors.extend(abs((l[k] or 0.)-(r[k] or 0.)) for k in ('background','person'))
            assert max(errors)<.002
            reloaded=run(folder,'cold_eval',key,'smoke',folder/'smoke/final.pt',ev='four')
            eval_error=0.
            for orig,new in zip(read(folder/'smoke/four.json'),reloaded):
                assert orig.keys()==new.keys()
                for k,v in orig.items():
                    if isinstance(v,float):
                        assert math.isfinite(v) and math.isfinite(new[k])
                        eval_error=max(eval_error,abs(v-new[k])/max(1.,abs(v)))
                    else:assert new[k]==v
            assert eval_error<.0001
            assert manifest()['binding']==key
            write(folder/'passed.json',dict(binding=key,gpu=gpu[0],smoke=stats,cold_updates=len(y),
                eval_error=eval_error,max_error=max(errors),formal_steps=0,next='5k'))
            return
        assert a.folder and a.folder.isdecimal()
        folder=ROOT/a.folder
        assert read(folder/'passed.json')['binding']==key
        if a.execute=='5k':
            assert not (folder/'formal.json').exists()
            prefix=[]
            ck=None
            if a.recover:
                candidates=[]
                for path in folder.glob('formal_*/**/*.pt'):
                    try:
                        info=read(path.with_suffix('.json'))
                        if info['binding']==key and info['phase']=='formal' and sha(path)==info['sha']:
                            candidates.append((info['step'],path))
                    except (OSError,ValueError):pass
                if candidates:
                    step,ck=max(candidates)
                    prefix=read(folder/(ck.parent.name+'.prefix.json'))
                    for line in (ck.parent/'trace.jsonl').read_text().splitlines():
                        if len(prefix)>=step:break
                        prefix.append(json.loads(line))
                    assert len(prefix)==step
            else:assert not list(folder.glob('formal_*'))
            name='formal_'+str(time.time_ns())
            # Keep the exact prefix via a sibling receipt for later restarts.
            rows=run(folder,name,key,'formal',ck,prefix=prefix)
            stats=ledger(prefix+rows)
            assert stats['steps']==5000
            write(folder/'formal.json',dict(binding=key,stats=stats,run=name,next='review four'))
        else:
            assert not a.recover
            h=read(folder/'formal.json')
            assert h['binding']==key
            if a.execute=='validation':
                assert len(read(folder/'clip/clip.json'))==51 and len(read(folder/'clip/handoff.json'))==12
            run(folder,a.execute,key,'formal',folder/h['run']/'final.pt',ev=a.execute)
if __name__=='__main__':main()
