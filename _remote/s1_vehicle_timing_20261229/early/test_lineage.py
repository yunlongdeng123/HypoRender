"""CPU-only synthetic test. Native class methods, in-memory logs, CPU tensors only."""
import os,sys,io,json,hashlib,inspect,textwrap
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from contextlib import ExitStack

assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
if os.nice(0)<15:
    os.nice(15-os.nice(0))
assert len(os.sched_getaffinity(0))==1
import early_rgb as e
D=e.HERE
K=e.H.parent/'s1_vehicle_knn_20261229'
H=e.H.parent/'s1_h35_20261227'
sys.path[:0]=[str(H/'coord'),str(K),str(K/'future')]
import run_coord as rc
tr=rc.child()['install'](D,D)
import torch,numpy as np
import position_lr,staged
import lineage as u
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_initialized()
assert Path(u.__file__).resolve()==D/'lineage.py'
assert Path(staged.__file__).resolve()==K/'future/staged.py'
assert Path(position_lr.__file__).resolve()==K/'position_lr.py'
cfg=tr.OmegaConf.load(e.T/'config_C.json')
cfg.densify_until_num_points=2997952
cfg.dynamic_densify_until_num_points=997952

def cpu_factory(fn):
    def redirected(*args,**kw):
        if kw.get('device')=='cuda':
            kw['device']='cpu'
        return fn(*args,**kw)
    return redirected

def reject(fn,kind=ValueError):
    try:
        fn()
    except kind:
        return
    raise AssertionError('bad input not rejected')

def same(a,b):
    assert type(a)==type(b)
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and a.device==b.device and torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            same(x,y)
    else:
        assert a==b

class Evidence:
    def sample(self,m,xyz,cam,actors):
        # Synthetic confidence rejection of the clone of actor a7 only.
        return (actors!=8).float(),torch.ones(len(xyz),dtype=torch.bool),None,None

def make_model(n=8):
    m=tr.ResearchActors(cfg,None)
    m.research_uid=torch.arange(n)
    m.research_next_uid=n
    m.research_generation=0
    m.surgery=None
    m.no_time_split=True
    m.t_grad=False
    m.percent_dense=.01
    m.abc_args=cfg
    m.abc_camera=NS()
    m.abc_evidence=Evidence()
    m.abc_confidence=torch.tensor([1.,1.,1.,1.,1.,.1,1.,1.])
    m.abc_rejected_births=0
    m.abc_birth=torch.zeros(n,dtype=torch.long)
    m.abc_error=torch.ones(n)
    m._actor_id=torch.tensor([4,18,4,8,18,19,19,10])
    m.denom=torch.zeros(n,1)
    m.xyz_gradient_accum=torch.zeros(n,1)
    m.t_gradient_accum=torch.zeros(n,1)
    m.max_radii2D=torch.zeros(n)
    size=torch.tensor([.005,.03,.025,.004,.03,.02,.007,.021])[:,None].repeat(1,3)
    opacity=torch.tensor([.3,.04,.4,.3,.4,.001,.31,.28])[:,None]
    entries=dict(xyz=torch.arange(n*3).reshape(n,3).float()/100,
                 f_dc=torch.arange(n*3).reshape(n,1,3).float()/100,
                 f_rest=torch.zeros(n,3,3),opacity=opacity.logit(),scaling=size.log(),
                 rotation=torch.tensor([[1.,0.,0.,0.]]).repeat(n,1),
                 t=torch.zeros(n,1),scaling_t=torch.zeros(n,1),velocity=torch.zeros(n,3))
    if n>8:
        m.abc_confidence=torch.cat((m.abc_confidence,torch.ones(n-8)))
        m._actor_id=torch.cat((m._actor_id,torch.full((n-8,),4,dtype=torch.long)))
        for k in ("scaling","opacity"):
            entries[k]=torch.cat((entries[k],entries[k][:1].repeat(n-8,1)))
        entries["xyz"]=entries["xyz"].remainder(.2)
    groups=[]
    for key,t in entries.items():
        p=torch.nn.Parameter(t)
        setattr(m,'_'+dict(f_dc='features_dc',f_rest='features_rest').get(key,key),p)
        groups.append(dict(name=key,params=[p]))
    m.optimizer=torch.optim.Adam(groups,lr=.001)
    for g in m.optimizer.param_groups:
        p=g['params'][0]
        m.optimizer.state[p]=dict(step=torch.tensor(5.),exp_avg=torch.full_like(p,.5),
                                  exp_avg_sq=torch.full_like(p,.25))
    m._t.grad=torch.zeros_like(m._t)
    return m

def step(m,grid,i,low,high,visible=None):
    n=len(m.get_xyz)
    m.abc_step=i
    m._t.grad=torch.zeros_like(m._t)
    visible=torch.ones(n,dtype=torch.bool) if visible is None else visible
    stats={}
    # Reuse native dual.backward's actual screen merge and Grid.observe path.
    env=torch.nn.Linear(1,1,bias=False)
    static=NS(get_xyz=torch.zeros((1,3)),**{k:torch.ones(1,requires_grad=True)
        for k in ('_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation')})
    b=NS(static=static,env=env,arm='R' if i<=2000 else 'SH',step=i)
    a,c=(torch.zeros((n+1,3),requires_grad=True) for _ in range(2))
    if i>=grid.first:
        loss=(a[1:,0]*low+c[1:,0]*high).sum()
        grid.backward(loss,a[0].sum()+c[0].sum(),env.weight.sum(),b,dict(viewspace_points=a),
                      dict(viewspace_points=c),stats)
        assert torch.equal(a.grad[1:,0],low+high)
    else:
        (a[1:,0]*low).sum().backward()
    view=tr.native.slice_screen(a,1,n+1)
    with torch.no_grad():
        changed=tr.native.densify(m,cfg,i,view,visible,torch.ones(n),.91,True)
    assert grid.pending is None and '_prune_optimizer' not in vars(m)
    return changed,stats

class Logs:
    def __init__(self):
        self.capacity=[]
        self.topology=[]
        self.writes=[]
    def __truediv__(self,key):
        return self
    def open(self,*args,**kwargs):
        return self
    def __enter__(self):
        return self
    def __exit__(self,*args):
        pass
    def write(self,s):
        self.capacity.append(json.loads(s))
    def save(self,out,arm,step,blob):
        self.writes.append(blob)
        return 'memory.npz'

def exercise(arm,active,partial=False,interrupt=False,full=False):
    torch.manual_seed(6543)
    np.random.seed(6543)
    log=Logs()
    n=672078 if full else 8
    m=make_model(n)
    floor=cfg.densify_grad_threshold*.5
    low=torch.tensor([.1,.2,1.4,1.4,1.1,1.8,1.8,1.4])*floor
    high=torch.tensor([6.,6.,.1,.1,-1.1,.1,.1,.2])*floor
    visible=torch.tensor([1,1,1,1,1,1,0,1],dtype=torch.bool)
    if full:
        assert arm in ('B5','B6')
        low=torch.cat((low,torch.zeros(n-8)))
        high=torch.cat((high,torch.full((n-8,),0.)))
        high[8:(335008 if arm=='B5' else 175008)]=floor*2
        visible=torch.cat((visible,torch.ones(n-8,dtype=torch.bool)))
    with ExitStack() as stack:
        use=stack.enter_context
        use(patch.object(tr.ResearchActors,'update_learning_rate',tr.ResearchActors.update_learning_rate))
        use(patch.object(tr.native,'densify',tr.native.densify))
        use(patch.object(tr,'_timing_rgb',None,create=True))
        del tr._timing_rgb
        use(patch.object(tr,'dual',None,create=True))
        use(patch.object(tr,'main',tr.main))
        use(patch.object(position_lr,'emit',lambda file,row:log.topology.append(row)))
        use(patch.object(staged,'Path',lambda p:log))
        if not full:
            # Reduce only the staged quota for an otherwise native 8-parent event.
            use(patch.object(staged,'cap',lambda i:9 if i<=5000 else 15))
            use(patch.object(staged,'INITIAL',8))
            fixture=textwrap.dedent(inspect.getsource(e.Grid.wrap))
            fixture=e.once(fixture,'cap=672078+(997952-672078)*eighths//8','cap=staged.cap(step)')
            scope=dict(vars(e),staged=staged)
            exec(compile(fixture,'cpu_fixture_quota','exec'),scope)
            use(patch.object(e.Grid,'wrap',scope['wrap']))
        use(patch.object(u,'_write',log.save))
        position_lr.install(tr,D)
        if arm in ('B6','B7'):
            staged.install(tr,D)
        grid=e.install(tr,arm)
        if active:
            reject(lambda:u.install(tr,'B0',D),AssertionError)
            u.install(tr,arm,D)
            reject(lambda:u.install(tr,arm,D),AssertionError)
        # CPU-only factory substitution for legacy hard-coded CUDA allocations.
        for name in ('zeros','ones','arange','full'):
            use(patch.object(torch,name,cpu_factory(getattr(torch,name))))
        use(patch.object(torch.cuda,'empty_cache',lambda:None))
        if partial:
            m.denom[0]=1
            m.xyz_gradient_accum[0]=low[0]
        elif not interrupt:
            for j in ([499,500] if full else range(1,600)):
                assert not step(m,grid,j,low,high,visible)[0]
        if interrupt:
            def stop(*args,**kwargs):
                raise RuntimeError('native failure')
            def task():
                with patch.object(m,'densify_and_split',stop):
                    step(m,grid,600,low,high,visible)
            reject(task,RuntimeError)
            assert '_prune_optimizer' not in vars(m) and not log.writes
            return
        changed,stats=step(m,grid,600,low,high,visible)
        assert changed and grid.windows is None
        assert m.abc_rejected_births==1
        results=[stats]
        first=m.research_uid.clone()
        if arm in ('B6','B7'):
            assert len(m.get_xyz)==(835015 if full else 9)
            # Closed staged capacity must not create a spurious event.
            z=torch.zeros(len(m.get_xyz))
            assert not step(m,grid,700,z,z)[0]
            # Release at 5001, allow a previous child to clone at 5100.
            m.abc_confidence.fill_(1.)
            m.abc_camera=None
            one=(m.research_uid==n).float()*floor*2
            assert not step(m,grid,5001,one,z)[0]
            changed,row=step(m,grid,5100,one,z)
            assert changed
            results.append(row)
        assert len(log.writes)==len(results)*int(active)
        assert len(log.topology)==len(results)
        assert all(x['dynamic_grid_window']['qualified']==y['qualified'] for x,y in zip(results,log.topology))
        state=dict(model=m.capture(),local=m.local_state(),research=m.research_state(),
                   rng=torch.get_rng_state(),capacity=log.capacity,topology=log.topology,
                   stats=[{k:v for k,v in row.items() if k!='vehicle_lineage'} for row in results])
        return state,results,log.writes,first

def disk_format(stats,blob):
    rec=json.loads(json.dumps(stats['vehicle_lineage']))
    key='lineage/{}_{:06d}.npz'.format(rec['arm'],rec['step'])
    rec['file']=key
    row=dict(step=rec['step'],stats={'vehicle_lineage':rec})
    path=D/key
    def read(p):
        assert p==path
        return blob
    with patch.object(Path,'read_bytes',read):
        return u.read_event(D,row)

def check_case(arm,full=False,partial=False):
    baseline=exercise(arm,False,partial,full=full)[0]
    state,rows,blobs,first=exercise(arm,True,partial,full=full)
    same(baseline,state)
    n=672078 if full else 8
    replay=u.Replay(arm,n)
    extra=(335000 if arm=='B5' else 175000) if full else 0
    receipt=[]
    for row,blob in zip(rows,blobs):
        meta,a=disk_format(row,blob)
        reject(lambda:u.unpack(blob+b'!',row['vehicle_lineage']['sha256']))
        replay.apply(meta,a)
        reject(lambda:replay.apply(meta,a))
        if meta['step']==600:
            assert replay.align(first.numpy(),meta['next_after'])[0].shape==(len(first),)
            assert meta['split_parents']==3 and meta['confidence_rejected']==1
            assert a['parent_uid'][a['split']].tolist()==[1,2,7,1,2,7]
            assert a['parent_uid'][~a['split']][:2].tolist()==[0,3]
            assert meta['partial_after_restore']==partial
            assert meta['retired']==[3,2,(9129 if arm=='B5' else 12066) if full else (0 if arm=='B5' else 2)]
            assert a['child_uid'][a['confidence_rejected']==1].tolist()==[n+1]
            assert not (a['confidence_rejected']<0).any()
            if partial:
                assert meta['gained_parents'] is None and meta['lost_parents'] is None
                assert (a['gained']==-1).all() and len(a['lost_uid'])==0
            else:
                assert a['lost_uid'].tolist()==[4]
                assert meta['gained_parents']==extra+2
                assert meta['gained_children']==extra+3
                assert meta['gained_kept']==(extra+1 if full else 3 if arm=='B5' else 1)
                if full:
                    assert meta['after']==(997952 if arm=='B5' else 835015)
                else:
                    assert a['gained'].tolist()==[1,0,1,0,0,1,0,0]
                    assert a['denominator'].tolist()==[600]*8
                    assert a['observed_hr'].tolist()==[600 if arm=='B7' else 101]*8
            out=dict(zip(a['child_uid'],a['outcome']))
            assert out[n+1]==2
            if not full:
                assert out[10]==out[13]==(0 if arm=='B5' else 3)
        else:
            assert meta['step']==5100 and a['parent_uid'].tolist()==[n]
            assert meta['hr_observed_from']==5001 and meta['gained_children']==0
        receipt.append({k:meta[k] for k in ('step','before','after','children','retired',
            'gained_parents','lost_parents','gained_children','gained_kept','partial_after_restore')})
    uid=state['research']['uid'].numpy()
    next_uid=state['research']['next_uid']
    reject(lambda:replay.align(uid[::-1],next_uid))
    reject(lambda:replay.align(uid,next_uid+1))
    direct,ancestry=replay.align(uid,next_uid)
    if arm!='B5':
        assert direct[-1]==0 and ancestry[-1]==(-1 if partial else 1)
    if not full:
        tags=state['model'][18].numpy()
        birth=state['local']['birth'].numpy()
        alpha=state['model'][6].detach().sigmoid().numpy().ravel()
        fields={}
        beams={}
        observations={}
        for t in set(tags.tolist()+[26]):
            sel=tags==t
            fields[t]=birth[sel],alpha[sel],None
            beams[t]=np.ones((2,int((alpha[sel]>=1/255).sum())))
            observations[t]=2 if t!=26 else 0
        mass=replay.attribution(uid,next_uid,tags,fields,beams,observations)
        assert mass['a25']['direct']['mass_share'] is None
        if not partial:
            assert mass['a3']['direct']['n']==1
            assert mass['a3']['ancestry']['n']==(1 if arm=='B5' else 2)
            assert abs(mass['a3']['direct']['mass_share']-1/(tags==4).sum())<1e-12
    return dict(arm=arm,partial_prefix=partial,full_size=full,events=receipt,
                known_direct=int((direct==1).sum()),known_ancestry=int((ancestry==1).sum()))

def main():
    cases=[check_case(a) for a in ('B5','B6','B7')]
    cases.append(check_case('B6',partial=True))
    exercise('B6',True,interrupt=True)
    cases.extend(check_case(arm,full=True) for arm in ('B5','B6'))
    assert not torch.cuda.is_initialized()
    result=dict(cpu_only=True,devices='CPU',training_updates=0,source={
        p.name:u.sha(p.read_bytes()) for p in (D/'lineage.py',D/'test_lineage.py',D/'early_rgb.py',
        Path(position_lr.__file__),Path(staged.__file__),e.T/'code/models.py',e.T/'engine/scene/gaussian_model.py')},
        cases=cases,checks=['Native ResearchActors and dual.backward on synthetic CPU tensors.',
        'Model, Adam state, UID, topology, capacity, grid statistics, confidence and CPU torch RNG identical on/off.',
        'Clone, repeat(2) split, rejected child UID, ordinary and excess prune, closed and reopened budget.',
        'Eligible parents in the 600-step fixture have 600 accepted samples. B5/B6 have 101 at 960. B7 has 600.',
        'Partial window unknown. Duplicate install, corrupted log, reordered or incomplete state rejected.',
        'In-memory NPZ roundtrip, two-event parent replay, aligned synthetic contribution and no-support case.',
        'Injected native failure releases the temporary observer.'],
        scope=['Synthetic gradients, camera evidence and point values. CUDA allocations redirected to CPU only in test.',
        'Eight-parent fixtures use reduced staged caps 9 and 15. Regular first windows simulate 600 observations.',
        'Full-size inputs start with 672078 rows and original caps. B5 samples 499,500,600. B6 also checks 700,5001,5100.',
        'No real CUDA training, native raster, full-state cold restore or experimental quality results.'])
    if sys.argv[1:]==['--receipt']:
        path=D/'lineage_cpu.json'
        data=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
        if path.is_file():
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print('receipt',u.sha(data))
    print('LINEAGE_CPU_PASS',len(cases),'fixtures')

if __name__=='__main__':
    main()
