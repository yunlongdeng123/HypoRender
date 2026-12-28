"""Matched vehicle position schedule test. Uses the pinned Z05 data, scoring, and smoke path."""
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
ARMS=('L05',)
assert __debug__ and R==base.W/B9.name/'coord/D/runtime'
def pins():
    old=c.inputs()
    assert old==read(c.G/'ready.json')['pins']
    files=[B/i for i in ('launch.py','position_lr.py','score/bridge.py','score/dual.py','score/summary.py','design.json')]
    files.extend([Z/'complete.json',Z/'formal_R/init_applied.json',R/'engine/scene/gaussian_model.py'])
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
    if root!=smoke:assert read(J/'test/coverage.json')['pass_sha']==token
    return token
def subprocess_stage(name,tag):
    ns=c.child();config(ns)
    orig=ns['install']
    def training(root,out):
        tr=orig(root,out)
        if tag not in ('preview','holdout'):
            import position_lr
            position_lr.install(tr,out)
            save(out/'intervention.json',dict(branch=name,code=sha(position_lr.__file__),binding=sha(root/'binding.json'),dynamic_xyz_initial=position_lr.INITIAL,dynamic_xyz_end=position_lr.END))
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
    c.compile_module(src,[("shutil.disk_usage(G).free>=2*2**30","shutil.disk_usage(G).free>=(650*2**20 if tag=='holdout' else 2*2**30)"),("str(A/'train_stage.py'),root.parent.name","str(A/'launch.py'),'child',root.parent.name"),
           ("q=root/tag/key,root/'test_R'/key","q=root/tag/key,BASE/'formal_R'/key")],ns)
    return ns
def topology(path):
    rows=base.rows(path/'topology.jsonl')
    assert rows[0]['step']==600 and all(sum(t['after'])<=997952 for t in rows)
    assert all(sum(t['qualified'])==sum(t['clone'])+sum(t['split']) for t in rows)
    return rows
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
        assert shutil.disk_usage(J).free > (5.3 if name=='test' else 3.25)*2**30
        if not root.exists():
            root.mkdir(parents=True,exist_ok=False)
            save(root/'binding.json',binding)
        assert read(root/'binding.json')==binding
        if name=='test':
            if not (root/'passed.json').exists():ns['smoke'](root,slot.fileno())
            token=base.gate(root)
            seq=base.rows(root/'test_R/steps.jsonl')
            cov=topology(root/'test_R')
            save(J/'test/coverage.json',dict(pass_sha=token,topology=cov))
            print('SMOKE',gate(root),len(cov),flush=True)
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
            save(root/'timeline.json',topology(root/'formal_R'))
        a,b=result
        assert len(seq)==5000 and b['restored']['parent']==a['sha256']
        assert ns['trace'](seq)==ns['trace'](sum((base.rows(Z/t/'steps.jsonl') for t in ['formal_R','formal_SH']),[]))
        diff=ns['compare'](root,seq,root)
        stats=dict(events=len(topology(root/'formal_R')),topology=sha(root/'timeline.json'))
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
