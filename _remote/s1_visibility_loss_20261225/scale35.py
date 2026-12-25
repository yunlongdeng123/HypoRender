"""Prepare the S1 continuation entry without touching either sealed 5K source.
The only CLI here is a CPU preflight. Use build_main from a separate GPU controller.
"""
import ast,hashlib,json,sys,types
from pathlib import Path
A=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
CANDIDATES={
 'road':('s1_road_fov_20261225','cdb257522652503253dc84a7bb8bd0bf7f10e579725b3ad1ec42987df4831ff8'),
 'visibility':(A.name,'5b364fc79df7fc951ebef7185bbd69e4aecb245df1256f89e736ed40d6a3dce5')}
TARGETS=(10000,15000,20000,25000,30000,35000)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<22),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def root(tag):return W/CANDIDATES[tag][0]/'road'
def bind(tag):
    d=root(tag)
    p=d/'job/formal_SH/complete_005000.pt'
    r=read(d/'job/complete.json')
    meta=read(Path(str(p)+'.json'))
    assert Path(r['checkpoint'])==p and r['training_updates']==5000
    assert sha(d/'build.json')==r['hardware']['build']
    assert sha(p)==meta['sha256']==r['sha256'] and p.stat().st_size==meta['bytes']
    assert meta['status']=='COMPLETE_STATE_SAVED' and meta['method']=='SH' and meta['step']==5000
    assert meta['origin']['sha256']==sha(d/'job/formal_R/complete_002000.pt')
    for k,v in read(d/'build.json')['files'].items():assert sha(d/'runtime'/k)==v,k
    return dict(checkpoint=str(p),sha256=r['sha256'],runtime=str(d/'runtime'),sampler=r['draws'])
def one(seq):
    a=list(seq)
    if len(a)!=1:raise ValueError('unexpected native trainer layout')
    return a[0]
def build_main(tag,engineering=False):
    path=root(tag)/'runtime/code/train.py'
    if sha(path)!=CANDIDATES[tag][1]:raise ValueError('trainer source mismatch')
    main=one(v for v in ast.parse(path.read_bytes()).body if isinstance(v,ast.FunctionDef) and v.name=='main')
    guard=ast.dump(ast.parse("cli.phase=='formal' and cli.until>10000",mode='eval').body)
    node=one(n for n in main.body if isinstance(n,ast.If) and ast.dump(n.test)==guard)
    node.test.values[1].comparators[0].value=TARGETS[-1]
    node.body[0].exc.args[0].value='Stop native synthesis at 35K.'
    m=one(n.value for n in ast.walk(main) if isinstance(n,ast.Assign) and
         any(isinstance(k,ast.Name) and k.id=='milestones' for k in n.targets))
    assert isinstance(m,ast.IfExp) and ast.literal_eval(m.orelse)==[2000,5000,10000,20000]
    for step in ((5100,) if engineering else (15000,25000,30000,35000)):
        m.orelse.elts.append(ast.Constant(value=step))
    return compile(ast.fix_missing_locations(ast.Module(body=[main],type_ignores=[])),str(path),'exec')
def arguments(parent,out,until,mode):
    # The original phase='replay' changes the schedule. All 35K adapter paths
    # require phase='formal' and a controller keeping engineering paths separate.
    info=read(Path(str(parent)+'.json'))
    assert sha(parent)==info['sha256'] and info['status']=='COMPLETE_STATE_SAVED'
    assert info['method']=='SH' and not out.exists()
    if mode=='formal':
        assert until==TARGETS[-1] and info['step']==5000
    elif mode=='smoke':assert info['step']==5000 and until==5111
    elif mode=='replay':assert info['step']==5100 and until==5111
    else:raise ValueError(mode)
    args=['--phase','formal','--method','SH','--shadow-geometry','R','--shadow-objective','domain',
          '--checkpoint-only','--resume',str(parent),'--until',str(until),'--output',str(out)]
    if mode=='smoke':args+=['--min-seconds','605']
    return args

def inspect(tag):
    args=read(root(tag)/'runtime/config_C.json')
    assert (args['neg_fov'],args['position_lr_max_steps'],args['densify_until_iter'],args['dynamic_densify_until_iter'])==(False,30000,15000,15000)
    for eng in (False,True):
        compiled=build_main(tag,eng)
        co=one(x for x in compiled.co_consts if isinstance(x,types.CodeType) and x.co_name=='main')
        assert 35000 in co.co_consts
        # Exercise argument parsing and both boundaries with no device or training call.
        scope={'argparse':__import__('argparse'),'torch':types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:False))}
        exec(compiled,scope)
        for goal,expect in [(35000,RuntimeError),(35001,ValueError)]:
            old=sys.argv
            try:
                sys.argv=['train.py','--until',str(goal),'--phase','formal','--method','SH','--shadow-objective','domain','--output','never']
                try:scope['main']()
                except expect as exc:
                    assert ('CUDA' in str(exc)) if goal==35000 else ('35K' in str(exc))
                else:raise ValueError('unexpected controller entry')
            finally:sys.argv=old
    return dict(source=CANDIDATES[tag][1],native_lr_horizon=30000,densify_until=15000,smoke_anchor=5100,
                guard_allows=35000,guard_rejects=35001,targets=TARGETS)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--bind'])
    out={k:inspect(k) for k in CANDIDATES}
    if '--bind' in sys.argv:
        for k,v in out.items():v.update(bind(k))
        assert out['road']['sampler']==out['visibility']['sampler']
        (A/'records/continuation.json').write_text(json.dumps(dict(variants=out,source=sha(Path(__file__)),gpu_steps=0),indent=1)+'\n')
    print('CPU entry check OK',list(out))
