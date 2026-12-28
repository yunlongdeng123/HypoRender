"""Drive one shared engineering smoke and five fresh 5K runs with archived Z05 code."""
import sys,os,time,shutil,fcntl,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent
B9=B.parent/'s1_h35_20261227'
sys.path.insert(0,str(B9/'coord'))
import run_coord as c
from run_coord import base,sha,read,save,R
J=base.W/B.name
Z=c.G/'z1/job'
CAMS=base.CAMS
ARMS=('F1','F2','S1','S2','S3')
assert __debug__ and R==base.W/B9.name/'coord/D/runtime'
def pins():
    old=c.inputs()
    assert old==read(c.G/'ready.json')['pins']
    files=[B/i for i in ('launch.py','supervision.py','validate.py','cpu.json','front/manifest.json','side/manifest.json','score/bridge.py')]
    files.extend([B9/'diagnosis/planning/contract.json',Z/'complete.json',Z/'formal_R/init_applied.json'])
    assert sha(Z/'formal_SH/complete_005000.pt.json')==read(B/'cpu.json')['checkpoint_meta']
    for k in ('front','side'):
        assert sha(J/k/'manifest.json')==sha(B/k/'manifest.json')
    assert all(sha(B/k)==s for k,s in read(B/'cpu.json')['sources'].items())
    return dict(old,extra={str(f):sha(f) for f in files})
def config(ns):
    # Immutable archived runtime. Bind outputs and clocks to this attempt only.
    base.G=J;base.freeze=pins
    ns.update(G=J,gate=gate)
    assert ns['R']==R and ns['PLAN']==c.PLAN
def gate(root):
    smoke=J/'test/job'
    token=base.gate(smoke)
    assert read(root/'binding.json')==read(smoke/'binding.json')
    assert read(J/'test/coverage.json')['pass_sha']==token
    return token
def subprocess_stage(name,tag):
    ns=c.child();config(ns)
    orig=ns['install']
    def training(root,out):
        tr=orig(root,out)
        if tag not in ('preview','holdout'):
            import supervision as s
            assert s.R==R and s.ARMS==ARMS
            s.install(tr,name)
            save(out/'intervention.json',dict(branch=name,code=sha(s.__file__),binding=sha(root/'binding.json')))
        return tr
    ns['install']=training
    ns['entry'](name,tag)
def driver():
    ns=c.controller();config(ns)
    ns.update(A=B,BASE=Z)
    import inspect
    # Driver child is the same checked stage except for its executable and
    # reference to the shared, immutable witness + confidence byte copies.
    src=(c.I/'driver.py').read_text()
    src=src[src.index('def child('):src.index('def smoke(')]
    c.compile_module(src,[("str(A/'train_stage.py'),root.parent.name","str(A/'launch.py'),'child',root.parent.name"),
           ("q=root/tag/key,root/'test_R'/key","q=root/tag/key,G/'test/job/test_R'/key")],ns)
    return ns
def changes(seq):
    by_arm={};by_cam={}
    for item in seq:
        h=item['stats']['supervision']
        for key,b in [(h['arm'],by_arm),(item['camera_name'],by_cam)]:
            r=b.setdefault(key,dict(steps=0,hits=0,n=0,a3=0,a17=0,masked=0,filled=0))
            r['steps']+=1;r['hits']+=int(h['n']>0)
            for k in ('n','a3','a17','masked','filled'):r[k]+=h.get(k,0)
    return dict(by_arm=by_arm,by_camera=by_cam)
def timeline(seq):
    out={}
    for step in [600,1200,2000,5000]:
        if step>len(seq):continue
        row=seq[step-1];assert row['step']==step
        key=['loss','static_points','dynamic_points','memory_peak_mib','step']
        out[str(step)]=dict(**{k:row[k] for k in key},**changes(seq[:step]))
    return out
def run(name):
    assert name in (*ARMS,'test')
    assert os.environ['S1_SUPERVISION']=='run'
    ns=driver()
    root=base.job(name)
    work=base.LOCK
    with work.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        binding=base.binding()
        assert binding['identity']['boot']==os.environ['S1_BOOT']
        assert shutil.disk_usage(J).free > (7 if name=='test' else 4)*2**30
        if not root.exists():
            root.mkdir(parents=True,exist_ok=False)
            save(root/'binding.json',binding)
        assert read(root/'binding.json')==binding
        if name=='test':
            if not (root/'passed.json').exists():ns['smoke'](root,slot.fileno())
            token=base.gate(root)
            seq=base.rows(root/'test_R/steps.jsonl')
            cov=changes(seq)
            assert set(cov['by_arm'])==set(ARMS) and all(r['hits']>0 for r in cov['by_arm'].values())
            save(J/'test/coverage.json',dict(pass_sha=token,**cov,timeline=timeline(seq)))
            print('SMOKE',gate(root),cov,flush=True)
            return
        token=gate(root)
        result=[];seq=[]
        for tag in ['formal_R','formal_SH']:
            if (root/tag/'finished.json').is_file():
                state,t=ns['stage'](root,tag)
            else:
                state,t=ns['child'](root,slot.fileno(),tag)
            assert state['draws']==read(Z/tag/'audit.json')['draws']
            if tag=='formal_R':
                assert state['seed']['before_parameters']==read(Z/tag/'init_applied.json')['before_parameters']
            assert sha(root/tag/'training_confidence.pt')==sha(root/'formal_R/training_confidence.pt')
            result.append(state);seq.extend(t)
            save(root/'timeline.json',timeline(seq))
        a,b=result
        assert len(seq)==5000 and b['restored']['parent']==a['sha256']
        assert ns['trace'](seq)==ns['trace'](sum((base.rows(Z/t/'steps.jsonl') for t in ['formal_R','formal_SH']),[]))
        diff=ns['compare'](root,seq,root)
        stats=changes(seq)
        assert list(stats['by_arm'])==[name] and stats['by_arm'][name]['hits']>0
        if not (root/'holdout/manifest.json').is_file():ns['child'](root,slot.fileno(),'holdout')
        evaluation=ns['cold_export'](root,'holdout',b)
        assert token==gate(root) and binding==base.binding()
        costs=ns['account'](root)
        assert costs['formal']['updates']==5000
        res=dict(status='TRAINING_AND_COLD_EXPORT_VERIFIED',name=name,gate=token,
                 first=a,second=b,checkpoint=b['checkpoint'],sha256=b['sha256'],draws=ns['dsha'](seq),
                 evaluation=evaluation,training_updates=5000,formal_cuda=a['cuda_s']+b['cuda_s'],
                 timing=costs,comparison=diff,changes=stats,finished_utc=ns['now']())
        save(root/'complete.json',res)
        print('FORMAL PASS',name,res['sha256'],stats,flush=True)
if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='cpu':
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
        assert not (J/'test/job').exists()
        ns=driver()
        save(J/'ready.json',dict(status='CPU_PLAN_VERIFIED',pins=pins()))
        save(B/'frozen.json',read(J/'ready.json'))
        print('PLAN VERIFIED',sha(J/'ready.json'))
    elif op=='run':run(*args)
    elif op=='child':subprocess_stage(*args)
    else:raise ValueError(op)
