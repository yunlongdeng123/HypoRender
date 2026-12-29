"""Physical raw 5K capture and validation on the exact original 39 held-out instants.
GPU: drivingeditor/bin/python -Bu score/bridge.py collect U05 /absolute/path/job
CPU: bash score/cpu.sh U05
"""
from pathlib import Path
import inspect,os,sys,time,resource
HERE=Path(__file__).resolve().parent
B=HERE.parents[1]/'s1_h35_20261227'
sys.path.insert(0,str(B/'coord'))
import readout_coord as z
from readout_coord import k
from contract5 import sha,read,save
X=k.W/HERE.parent.name/'score'
A=z.OUT
LROOT=k.W/'s1_vehicle_lr_20261228/score/L05'
LBRIDGE=HERE.parents[1]/'s1_vehicle_lr_20261228/score/bridge.py'
assert sha(LBRIDGE)=='20915f51083dbf5644a20cd0b5725a1e8ac0278b5a34aaa541831a3542c87ae2'
assert sha(LROOT/'manifest.json')=='39b0bd4a59efbde0d4bcd6c3ad62ad16d6bf990369d69bd3b6cdf0e407830263'
REF={'A':'D05','U05':'L05'}
ARMS=tuple(t for t in REF if t!='A')
PINS={'coord/readout_coord.py':'07894b2d21393efe0b622fe8d257e96590bef830ef8883d6849f0a2611b578e9',
      'init_eval/contract5.py':'71dbd0633cfe960c6520a087a0a3f20d21d271c9aac687938ff79e55d4ea06ae',
      'init_eval/capture.py':'b83ab81264304a65593e3c6bcbff0866d851181f8e2825f2ec7b2e6ea6d5c31a',
      'init_eval/metrics.py':'0e8d8ffa0f201cca9fa6629be5eb541ee2f9165bbb805287859c032c48525f0e',
      'init_eval/road5.py':'7f14f24695baf5394b28cd357797abe256f56fa10c4b6bef7a0347c7363a4bd1',
      'init_eval/photo.py':'5ba48a5a9f4395cab94013d31e1aa0ffeca6bdcbeb7eac86fe31cd4fed2de7f1',
      'coord/dual_reference.py':'fb7799415f507d23b15c693e388121d3f939e400b4e68d67a6e128ab8262c7fc'}
assert __debug__ and B==k.PROJECT
assert all(sha(B/name)==p for name,p in PINS.items())
assert sha(A/'manifest.json')=='d14a571f0c680c48cbc2a90bc62246d3d13a09d4df4b3ef291f8d3775a5258f4'
assert sha(z.BIND)==read(z.J/'trials/ready.json')['pins']['plan']
def root(t):
    assert t in (*ARMS,'A','L05','Z05','D05')
    if t in ('Z05','A'):return A
    if t=='L05':return LROOT
    if t=='D05':return k.ROOT/t
    return X/t
def arm(t):
    return k.Arm(root(t),'Z05' if t=='A' else t)
def configure(tag):
    z.adapt()
    old=k.verify
    # Use the exact capture verifier with this adapter's source and branch labels.
    ns=dict(vars(k),EXPERIMENTS=ARMS,ADAPTER=Path(__file__))
    code=inspect.getsource(z.orig)
    key="rec['source']==sha(HERE/'capture.py')"
    assert code.count(key)==1
    exec(code.replace(key,"rec['source']==sha(ADAPTER) and rec['reader_sha']==sha(HERE/'capture.py')"),ns)
    legacy=dict(vars(k),EXPERIMENTS=('L05',),ADAPTER=LBRIDGE)
    exec(code.replace(key,"rec['source']==sha(ADAPTER) and rec['reader_sha']==sha(HERE/'capture.py')"),legacy)
    def verify(path,t,rec=None,full=False):
        if t=='L05':
            assert path==LROOT
            checked=legacy['verify'](path,t,rec,full)
            assert checked==read(path/'manifest.json') and checked['plan']==sha(z.BIND)
            return checked
        if t not in ARMS:return old(path,t,rec,full)
        assert path==root(t)
        result=ns['verify'](path,t,rec,full)
        assert result['plan']==sha(z.BIND) and result['runtime']==str(z.R)
        assert result['config']==sha(z.R/'config_C.json') and result['protocol']==sha(z.R/'protocol.json')
        p=Path(result['checkpoint_path'])
        assert p.name=='complete_005000.pt' and p.parent.name=='formal_SH'
        assert result['checkpoint']==read(p.with_suffix('.pt.json'))['sha256']==read(p.parents[1]/'complete.json')['sha256']
        return result
    k.verify=verify
    if tag in REF:k.arms=lambda a:[arm(REF[tag]),arm(tag)]
def collector():
    src=(k.HERE/'capture.py').read_text()
    for a,b in [
       ("if tag=='I05':\n        assert k.sha(k.JOB/'init/plan.npz')==k.read(k.PROJECT/'plan.json')['plan']",
        "assert tag in ARMS and runtime==RCOORD and k.sha(BIND)==k.read(READY)['pins']['plan']"),
       ("result=dict(proof,status=","result=dict(proof,reader_sha=k.sha(k.HERE/'capture.py'),status="),
       ("plan=k.sha(k.JOB/'init/plan.npz') if tag=='I05' else None","plan=k.sha(BIND)")]:
        assert src.count(a)==1
        src=src.replace(a,b)
    ns=dict(__file__=__file__,__name__='density_capture',ARMS=ARMS,RCOORD=z.R,BIND=z.BIND,READY=z.J/'trials/ready.json')
    exec(compile(src,__file__,'exec'),ns)
    return ns
def collect(t,job):
    assert t in ARMS and job.is_absolute()
    path=job/'formal_SH/complete_005000.pt'
    done=read(job/'complete.json')
    assert done['sha256']==read(path.with_suffix('.pt.json'))['sha256']
    ns=collector()
    with ns['e'].slot():
        # Preserve a failed partial capture under a separate name for diagnosis.
        dst=root(t)
        if dst.exists() and not (dst/'manifest.json').exists():
            assert dst.resolve()==dst and dst.parent==X
            keep=dst.with_name(dst.name+'-partial-'+str(time.time_ns()))
            assert not keep.exists()
            dst.rename(keep)
        ns['collect'](t,path,z.R,dst)
    assert k.verify(dst,t,full=True)['checkpoint']==done['sha256']
def main():
    op,*args=sys.argv[1:]
    t=args[0] if args else 'A'
    assert t in REF
    configure(t)
    if op=='collect':
        collect(t,Path(args[1]))
        return
    k.single()
    if op=='check':
        collector()['check']()
    elif op=='verify':
        for p in k.arms(None):
            rec=k.verify(p.root,p.tag,full=True)
            print('VERIFIED',p.tag,p.manifest,rec['checkpoint'],flush=True)
    elif op in ('metrics','road5','photo'):
        path=k.HERE/(op+'.py')
        text=path.read_text()
        if op=='metrics':
            key="'without_a19','without_a11'"
            assert text.count(key)==1
            text=text.replace(key,"'without_a3',"+key)
        sys.argv=[op+'.py','score','--out',str(X/'records'/t)]
        exec(compile(text,str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
    else:raise ValueError(op)
if __name__=='__main__':
    main()
    print('peak_RSS_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

