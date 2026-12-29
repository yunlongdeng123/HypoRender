"""B6. B2 training with an independent RGB switch at step 500."""
import sys,os,time,shutil,fcntl,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent
B9=B.parent/'s1_h35_20261227'
sys.path.insert(0,str(B9/'coord'))
import run_coord as c
from run_coord import base,sha,read,save,R
J=base.W/B.name
ORIGINAL=c.G/'z1/job'
B0=B.parent/'s1_vehicle_lr_20261228'
Z=base.W/B0.name/'L05/job'
CAMS=base.CAMS
ARMS=('V05',)
assert __debug__ and R==base.W/B9.name/'coord/D/runtime'
E=B.parent/'s1_vehicle_timing_20261229'/'early'
HI=B.parent/'s1_d_hires_20261227'
P2=B.parent/'s1_vehicle_staged_20261229'
sys.path.insert(0,str(E))
from grid_audit import verify_leg,verify_grids
def bind_rgb(tr,out):
    import early_rgb,lineage,prune_proxy
    for mod in (early_rgb,lineage,prune_proxy):
        assert Path(mod.__file__).resolve()==E/(mod.__name__+'.py')
    early_rgb.install(tr,'B6')
    lineage.install(tr,'B6',out)
    import growth
    growth.install(tr,out)
    assert tr.native.densify._guarded
    assert tr.dual is tr._timing_rgb and tr.dual.first==500 and tr.dual.arm=='B6'
    assert tr.native.densify._uid_ledger and tr.native.densify._staged
    assert set(('dual','routing_backward'))<=set(tr.main.__code__.co_names)
def pins():
    old=c.inputs()
    assert old==read(c.G/'ready.json')['pins']
    files=[B/i for i in ('launch.py','position_lr.py','actor_scale.py','score/bridge.py','score/dual.py','score/summary.py','score/fixed_pair.py','score/cpu.sh','design.json','staged.py')]
    files.extend([Z/'complete.json',Z/'formal_R/init_applied.json',R/'engine/scene/gaussian_model.py'])
    assert sha(B/'position_lr.py')==sha(B0/'position_lr.py')==read(Z/'formal_R/intervention.json')['code']
    rgb=read(HI/'records/rgb_check.json')
    manifest=Path(rgb['cache'])/'manifest.json'
    assert rgb['status']=='VERIFIED' and rgb['source_py']==sha(HI/'native_rgb.py')
    assert sha(manifest)==rgb['manifest_sha256'] and (R/'inputs/image/image_0').samefile(rgb['legacy_source'])
    spec=read(B/'design.json')
    assert spec['arm']=='B6-guarded' and spec['source']==sha(E.parent/'design.json')
    assert spec['method']==read(E.parent/'design.json')['arms']['B6']
    assert spec['reference_sha256']['5000']==read(P2/'records/P05.json')['weights']
    assert spec['reference_sha256']['10000']==read(P2/'records/P10.json')['checkpoints']['P10']['sha']
    files.extend([E/'early_rgb.py',E/'lineage.py',E/'prune_proxy.py',E.parent/'design.json',
        HI/'dual.py',HI/'native_rgb.py',HI/'records/rgb_check.json',manifest,
        B/'grid_audit.py',B/'preflight.py',B/'receipt.py',B/'seal.py',B/'queue.sh',
        B/'eval_lr.py',B/'whole.py',B/'stage_geometry.py',B/'rescue_road.py',B/'overlap.py',B/'post5.sh',
        B/'screen.py',B/'tail_actor.py',P2/'records/P05.json',P2/'records/P10.json'])
    for name, digest in spec['growth_sources'].items():
        assert sha(B/name)==digest
        files.append(B/name)
    meta=spec['baseline_sha256']
    assert read(Z/'complete.json')['sha256']==meta['5000']
    assert read(ORIGINAL/'complete.json')['draws']==read(Z/'complete.json')['draws']
    assert read(B0/'records/L10.json')['checkpoints']['L10']['sha']==meta['10000']
    files.extend([B0/'records/L10.json',ORIGINAL/'complete.json',Z/'formal_R/intervention.json'])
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
    proof=verify_grids(smoke,('test_R','replay','test_SH'))
    if root!=smoke:assert read(J/'test/coverage.json')['grid']==proof
    return token
def subprocess_stage(name,tag):
    ns=c.child();config(ns)
    orig=ns['install']
    def training(root,out):
        tr=orig(root,out)
        if tag not in ('preview','holdout'):
            import position_lr,actor_scale
            assert not getattr(tr.ResearchActors.canonicalize,'local_scale',False)
            position_lr.install(tr,out)
            import staged
            assert Path(staged.__file__).resolve()==B/'staged.py'
            staged.install(tr,out)
            assert tr.native.densify._staged
            bind_rgb(tr,out)
            save(out/'intervention.json',dict(arm="B6-guarded",early_sha=sha(E/'early_rgb.py'),lineage_sha=sha(E/'lineage.py'),prune_proxy_sha=sha(E/'prune_proxy.py'),first_960=500,staged_sha=sha(B/"staged.py"),actor_knn=False,branch=name,scale_code=sha(actor_scale.__file__),code=sha(position_lr.__file__),binding=sha(root/'binding.json'),dynamic_xyz_initial=position_lr.INITIAL,dynamic_xyz_end=position_lr.END))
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
    import staged
    capture=[r for r in base.rows(path/'capacity.jsonl') if r['event']]
    assert [t['step'] for t in rows]==[r['step'] for r in capture]
    assert rows[0]['step']==600
    for t,r in zip(rows,capture):
        assert sum(t['after'])==r['after']<=r['cap']==staged.cap(r['step'])
        assert r['actors']==t['actors'] and r['qualified']==t['qualified']
        assert sum(t['before_cap'])-r['after']==sum(sum(x) for x in r['pruned']['capacity_prune'].values())
    assert all(sum(t['qualified'])==sum(t['clone'])+sum(t['split']) for t in rows)
    return rows
def verify_init(root,stage):
    assert not list(root.glob('*/actor_scale.json'))
    assert not read(root/stage/'intervention.json')['actor_knn']
    return sha(root/stage/'init_applied.json')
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
            save(J/'test/coverage.json',dict(pass_sha=token,topology=cov,grid=verify_grids(root,('test_R','replay','test_SH')),init=verify_init(root,"test_R")))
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
        stats=dict(grid=verify_grids(root,('formal_R','formal_SH')),init=verify_init(root,"formal_R"),events=len(topology(root/'formal_R')),topology=sha(root/'timeline.json'))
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
