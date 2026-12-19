"""Continue the articulated scene from its sealed 5K state. No writes to the parent."""
import os, sys, inspect, fcntl, shutil, subprocess as sp, json, hashlib, time
from pathlib import Path

E=Path(__file__).resolve().parent
Q=E.parent/'scene065_articulated31_r2'
R=Q/'runtime'
F=Q/'runs/1797700222344123998'
H=Q/'runs/traffic35_v1'
P=H/'parent/complete_005000.pt'
KEY='bf74e3f23288accf8846f65215292ad0e15f783c637092d133ebf241e65935af'
BASE_SHA='77dfd5772ef654796b0a9b8d79d6593b85841e8fd585d6a0624a24d330f5860d'
sys.path[:0]=[str(R/'code'),str(Q)]
import launch as job
from core import spec
from launch import read,write,sha,checked

def link(ck,dest):
    checked(ck)
    dest.parent.mkdir(exist_ok=True,parents=True)
    for ext in ('','.json'):
        a,b=Path(str(ck)+ext),Path(str(dest)+ext)
        if not b.exists():os.link(a,b)
        assert a.samefile(b)
    return checked(dest)

def replace(code,x,y):
    assert code.count(x)==1,x
    return code.replace(x,y)

def prepare():
    assert job.verify()==KEY and sha(F/'sh_5k'/P.name)==BASE_SHA
    assert read(F/'sh_5k/finished.json')['counters']['optimizer_updates']==5000
    H.mkdir(exist_ok=True)
    link(F/'sh_5k'/P.name,P)
    proof=read(F/'smoke_passed.json')
    assert proof['binding']==KEY and proof['seconds']>=600
    if not (H/'smoke_passed.json').exists():shutil.copyfile(F/'smoke_passed.json',H/'smoke_passed.json')
    assert read(H/'smoke_passed.json')==proof

def go(mode,checkpoint,out):
    assert __debug__ and mode in ('smoke','replay','formal')
    assert out.parent==H and not out.exists() and out.name.startswith(mode+'_')
    ck=checked(checkpoint)
    receipt=read(str(ck)+'.json')
    assert receipt['method']=='SH'
    first=receipt['step']
    if mode=='smoke':assert ck==P
    if mode=='replay':assert first==5200 and ck.parent.name.startswith('smoke_')
    if mode=='formal':
        proof=read(H/'extension_smoke_passed.json')
        assert proof['binding']==KEY and proof['seconds']>=600 and proof['worker']==sha(__file__)
        assert 5000<=first<35000 and (ck==P or ck.parent.name.startswith('formal_'))
    assert sha(Q/'core/spec.py')=='dd1369e54c9bc30df38e64a90146ebf47afa9938e3e636b724055629fb87958a'
    entry=F/'periodic_train.py'
    assert sha(entry)=='c3bc5a33edb726f9aa3147cdcc4d4bda6d3d5679b8454e8d4adc21e92aa6bb5a'
    gate=replace(inspect.getsource(spec.verify_launch),'cli.until>5000','cli.until>35000')
    scope=dict(spec.__dict__)
    exec(compile(gate,str(E/'extension_gate.py'),'exec'),scope)
    src=replace(entry.read_text(),'cli.until>10000','cli.until>35000')
    src=replace(src,'This revision stops at10K;20K is not in the current contract.','Stop at 35K.')
    src=replace(src,'milestones=[600,2000] if engineering else [2000,5000]', 'milestones=[5200] if ext_mode=="smoke" else [10000,20000,30000]')
    src=replace(src,'=setup(cli,out)','=setup(cli,out,write_restore_probe=ext_mode=="replay")')
    out.mkdir()
    write(out/'continuation.json',dict(parent=receipt['sha256'],first=first,mode=mode,source=sha(entry),worker=sha(__file__),
        effective=hashlib.sha256(src.encode()).hexdigest(),gate=hashlib.sha256(gate.encode()).hexdigest(),
        binding=KEY,pid=os.getpid(),started=time.time()))
    os.chdir(R)
    os.environ.update(PED31_RUN=KEY,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TMPDIR=str(R/'tmp'))
    sys.argv=[str(entry),'--method','SH','--phase','formal','--until','35000' if mode=='formal' else '5211',
        '--min-seconds','610' if mode=='smoke' else '0','--shadow-geometry','R','--shadow-objective','domain',
        '--checkpoint-only','--output',str(out),'--resume',str(ck)]
    env=dict(__name__='extended35',__file__=str(entry),ext_mode=mode)
    exec(compile(src,str(entry),'exec'),env)
    env['verify_launch']=scope['verify_launch']
    env['main']()
    write(out/'exit_ok.json',dict(t=time.time(),step=read(out/'finished.json')['step']))

if __name__=='__main__':
    with (Q/'exclusive.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare()
        mode,name,source=sys.argv[1:]
        marker=H/'active.lock'
        marker.write_text(str(os.getpid()))
        try:go(mode,P if source=='parent' else Path(source),H/name)
        finally:marker.unlink(missing_ok=True)
