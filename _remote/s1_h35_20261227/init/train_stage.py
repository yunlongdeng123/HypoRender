"""One child process. Preserve archived D source and redirect its writable scratch."""
from initlib import *
import ast, types, gc, ctypes
import numpy as np
import sigma_only

def guard_archive():
    def permitted(p):
        if isinstance(p,(bytes,str,os.PathLike)):
            path=Path(os.fsdecode(p))
            if D in path.absolute().parents or D in path.resolve().parents:
                raise PermissionError('Archived D is read-only: '+str(p))
    def audit(event,v):
        if event=='open' and v[2] is not None and v[2]&(os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR):
            permitted(v[0])
        if event in ('os.rename','os.link','os.symlink'):
            permitted(v[0]);permitted(v[1])
        if event in ('os.remove','os.rmdir','os.chmod','os.truncate','os.utime'):
            permitted(v[0])
    sys.addaudithook(audit)

def install(root,out):
    # Same archive as H15. Redirect dataset transform, road seed log, locks
    # and temporary markers before the first Scene is constructed.
    guard_archive()
    sys.path[:0]=[str(R/'code'),str(HI)]
    import fixed as fx
    assert fx.R==R and Path(fx.__file__)==HI/'fixed.py'
    phase=types.ModuleType('phase_barrier')
    phase.__file__=str(R/'code/phase_barrier.py')
    src=Path(phase.__file__).read_text()
    assert src.count("DIR=ROOT/'coordination'")==1
    phase.LOCAL=root/'coordination'
    exec(compile(src.replace("DIR=ROOT/'coordination'","DIR=LOCAL"),phase.__file__,'exec'),vars(phase))
    sys.modules['phase_barrier']=phase
    import train,models,route
    assert train.ROOT==R and route.ARM=='D' and train.phase is phase.phase
    assert train.RoadStatic is models.RoadStatic and train.apply_capture_mask.__module__=='capture_box_init'
    native_atomic=models.atomic
    def write_local(path,info):
        assert Path(path)==R/'evidence/road_initialization_latest.json'
        native_atomic(out/'road_initialization_latest.json',info)
    models.atomic=write_local
    fx.loaders(out)
    return train

def init_hook(train,out,target,sha_plan,enable):
    original=train.apply_capture_mask
    hit=[]
    def hook(model,mask_path,receipt_path):
        if not enable or hit:raise RuntimeError('Seed intervention must occur once at step zero')
        receipt=original(model,mask_path,receipt_path)
        plan=sigma_only.load_plan(target,sha_plan)
        report=sigma_only.apply(model,receipt,plan,sha_plan)
        save(out/'init_applied.json',report)
        hit.append(report)
        print('INIT_SCALE',report['changed'],report['probe'],report['after_parameters']['scaling'],flush=True)
        return receipt
    train.apply_capture_mask=hook
    return hit

def compiled_export():
    # Invoke the original preview/holdout code, excluding only downstream
    # collectors that write to the old D folders. They are deliberately separate.
    module=ast.parse((H/'render.py').read_text())
    fn,=[x for x in module.body if isinstance(x,ast.FunctionDef) and x.name=='export']
    blocks=[x for x in ast.walk(fn) if isinstance(x,ast.If) and any(
        isinstance(n,ast.ImportFrom) and n.module=='export_extra' for n in x.body)]
    block,=blocks
    assert ast.unparse(block.test)=='not smoke'
    block.body=[ast.Pass()]
    return compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(H/'render.py'),'exec')

def export(root,tag):
    from types import SimpleNamespace
    from PIL import Image
    smoke=tag=='preview'
    previous='test_SH' if smoke else 'formal_SH'
    end=read(root/previous/'finished.json')
    check=Path(end['checkpoint'])
    assert check.parent==root/previous
    verify(check,'SH',end['step'])
    out=root/tag
    train=install(root,out)
    assert not out.exists()
    namespace=dict(setup=lambda name:(root,R),sys=sys,SimpleNamespace=SimpleNamespace,np=np,Image=Image,
        CAMS=CAMS,read=read,save=save,sha=sha,math=math)
    exec(compiled_export(),namespace)
    namespace['export']('D',check,out,'smoke' if smoke else 'formal')
    assert not (out/'init_applied.json').exists()
    assert read(out/'transform.json')['float32_equal']

def check_restore(before,after,exact,early_shadow=False):
    # Exact replay validates all saved state. The R -> SH transition
    # intentionally changes method, origin and shadow bookkeeping.
    import torch
    from checkpoint import load
    from collections import Counter
    x=load(before)
    y=load(after)
    assert x.keys()==y.keys()
    except_keys=set() if exact else {'method','origin','shadow_contract'}
    if not exact:
        assert x['method']=='R' and y['method']=='SH' and x['step']==y['step']==2000
        assert x['shadow_contract']['variant']=='legacy' and y['shadow_contract']['variant']=='domain'
        assert x['shadow_contract']['evidence_sha256']==y['shadow_contract']['evidence_sha256']
        assert y['origin']['source']==str(before) and y['origin']['shared_updates']==2000
        if early_shadow:except_keys.update(('receiver_cache','road_cache'))
    counts=Counter()
    def same(a,b,key):
        if torch.is_tensor(a):
            assert torch.equal(a,b),key
            counts['tensors']+=1
        elif isinstance(a,np.ndarray):
            assert np.array_equal(a,b),key
            counts['arrays']+=1
        elif isinstance(a,dict):
            assert a.keys()==b.keys(),key
            for k in a:same(a[k],b[k],f'{key}.{k}')
        elif isinstance(a,(tuple,list)):
            assert type(a)==type(b) and len(a)==len(b),key
            for k,(u,v) in enumerate(zip(a,b)):same(u,v,f'{key}.{k}')
        else:
            assert a==b,key
            counts['leaves']+=1
    same({k:v for k,v in x.items() if k not in except_keys},
         {k:v for k,v in y.items() if k not in except_keys},'restore')
    assert counts['tensors']>0 and counts['arrays']>0
    return dict(**counts,exact=exact,exclusions=sorted(except_keys),parent=sha(before),probe=sha(after))

def run(root,tag,pins):
    out=root/tag
    method,phase,step,anchor,shared=OPS[tag]
    minimum=max(0.,601.-read(root/'test_R/finished.json')['training_cuda_event_seconds']) if tag=='test_SH' else 0.
    cmd=argv(root,tag,minimum)
    assert not (out/'steps.jsonl').exists()
    if anchor:verify(root/anchor,'R',600 if tag=='replay' else 2000)
    save(out/'request.json',dict(method=method,phase=phase,goal=step,anchor=str(root/anchor) if anchor else 'None',
        shared=shared,minimum=minimum,argv=cmd,plan=pins['plan']))
    tr=install(root,out)
    assert tr.torch.cuda.is_available() and tr.torch.cuda.device_count()==1
    hit=init_hook(tr,out,PLAN,pins['plan'],anchor is None)
    # The historical C/D/E smoke rotates objectives. This engineering
    # check exercises only the requested D objective, as used in formal D.
    if phase in ('smoke','replay'):
        original_route=tr.route
        tr.route=lambda p,cam,routed,stats,b,shift,engineering:original_route(p,cam,routed,stats,b,shift,False)
    native_setup=tr.setup
    def setup(cli,folder,**kwargs):
        scene,b,sgcm,counters,origin,first,witness=native_setup(cli,folder,**kwargs)
        assert folder==out and counters['optimizer_updates']==first
        assert read(out/'loaded_protocol.json')==read(BASE/'formal_R/loaded_protocol.json')
        assert counters['smoke']==(phase in ('smoke','replay'))
        assert len(hit)==int(anchor is None) and b.handoff is None and not b.args.neg_fov
        assert read(out/'transform.json')['float32_equal'] and (out/'road_initialization_latest.json').is_file()
        if not anchor:
            assert first==0 and not b.static.optimizer.state
        else:
            assert first==(600 if tag=='replay' else 2000)
            if shared:assert origin['source']==str(root/anchor) and origin['sha256']==sha(root/anchor)
            probe=out/'restore_probe_complete.pt'
            verify(probe,method,first)
            proof=check_restore(root/anchor,probe,not shared,tag=='test_SH')
            save(out/'restore.json',proof)
            gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0)
        return scene,b,sgcm,counters,origin,first,witness
    tr.setup=setup
    sys.argv=cmd
    tr.main()

def entry(name,tag):
    # Separate process per training segment or evaluation, inherited lock only.
    fd=int(os.environ['S1_INIT_LOCK'])
    assert os.path.samefile(fd,LOCK)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    root=job(name)
    info=read(root/'binding.json')
    assert info==binding()
    if tag in ('formal_R','formal_SH','holdout'):gate(root)
    if tag in ('preview','holdout'):export(root,tag)
    else:run(root,tag,info['sources'])

if __name__=='__main__':
    entry(*sys.argv[1:])
