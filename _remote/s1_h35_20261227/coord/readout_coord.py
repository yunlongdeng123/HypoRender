"""Reuse the paired physical capture. Capture and evaluation always identify this third arm as Z05."""
import os,sys,inspect,runpy
from pathlib import Path
A=Path(__file__).resolve().parent
I=A.parent/'init_eval'
sys.path.insert(0,str(I))
import contract5 as k
J=k.JOB/'coord';R=J/'D/runtime';BIND=J/'D/build.json'
OUT=J/'eval/Z05'
orig=k.verify
def adapt():
    ns=vars(k).copy()
    ns.update(EXPERIMENTS=('Z05',),ADAPTER=Path(__file__))
    code=inspect.getsource(orig)
    key="rec['source']==sha(HERE/'capture.py')"
    assert code.count(key)==1
    exec(code.replace(key,"rec['source']==sha(ADAPTER) and rec['reader_sha']==sha(HERE/'capture.py')"),ns)
    def verify(root,tag,rec=None,full=False):
        if tag!='Z05':return orig(root,tag,rec,full)
        result=ns['verify'](root,tag,rec,full)
        assert result['plan']==k.sha(BIND) and result['runtime']==str(R)
        assert result['config']==k.sha(R/'config_C.json')
        assert result['checkpoint']==k.read(Path(result['checkpoint_path']+'.json'))['sha256']
        return result
    k.verify=verify
    k.arms=lambda a:[k.Arm(k.ROOT/'D05','D05'),k.Arm(OUT,'Z05')]
def capture(check,attempt):
    src=(I/'capture.py').read_text()
    for u,v in [
        ("if tag=='I05':\n        assert k.sha(k.JOB/'init/plan.npz')==k.read(k.PROJECT/'plan.json')['plan']",
            "assert tag=='Z05' and runtime==RCOORD and k.sha(BIND)==k.read(READY)['pins']['plan']"),
        ("result=dict(proof,status=","result=dict(proof,reader_sha=k.sha(k.HERE/'capture.py'),status="),
        ("plan=k.sha(k.JOB/'init/plan.npz') if tag=='I05' else None","plan=k.sha(BIND)")]:
        assert src.count(u)==1
        src=src.replace(u,v)
    ns=dict(__file__=__file__,__name__='coord_capture',RCOORD=R,BIND=BIND,READY=J/'trials/ready.json')
    exec(compile(src,__file__,'exec'),ns)
    if check:
        ns['check']()
        return
    job=J/'trials'/attempt/'job'
    done=k.read(job/'complete.json')
    path=job/'formal_SH/complete_005000.pt'
    assert done['sha256']==k.read(path.with_suffix('.pt.json'))['sha256']
    with ns['e'].slot():
        ns['collect']('Z05',path,R,OUT)
    print('verified',k.verify(OUT,'Z05',full=True)['checkpoint'])
def main():
    op,*args=sys.argv[1:]
    adapt()
    if op in ('check','collect'):
        capture(op=='check',*args)
    elif op in ('metrics','photo','road5'):
        sys.argv=[op+'.py','score','--out',str(A/'records')]
        runpy.run_path(str(I/(op+'.py')),run_name='__main__')
    else:raise SystemExit(2)
if __name__=='__main__':main()

