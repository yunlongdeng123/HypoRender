"""One exclusive GPU. Validate smoke, paired 5K to 10K, then close."""
from fixed import *
import fcntl
def gpu():
    def smi(what):
        return subprocess.check_output(['nvidia-smi','--query-'+what,'--format=csv,noheader'],text=True).strip()
    assert not smi('compute-apps=pid')
    return dict(gpu=smi('gpu=uuid,name,memory.total'),boot=boot())
def files():
    files=[A/k for k in ('fixed.py','extend.py','reset_probe.py','render.py','launch.py','start.sh','metrics/mass.py','colors/capture.py','inject.py','preflight.py','release.py')]
    files+=sorted(p for p in (A/'front').rglob('*') if p.suffix in ('.py','.json'))
    return {str(p.relative_to(A)):sha(p) for p in files}
def status(phase):
    print(time.strftime('%F %T',time.gmtime()),phase,mem(),flush=True)
    save(G/'phase.json',dict(phase=phase,time=time.time(),free=mem()))
def child(log,args):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab') as f:
        subprocess.run(list(map(str,[T,'-Bu',*args])),stdout=f,stderr=subprocess.STDOUT,check=True,cwd=A)
def rows(d):
    return [json.loads(l) for l in (d/'steps.jsonl').read_text().splitlines()]
def ready():
    q=read(A/'records/preflight.json')
    assert q['sources']==files() and q['bind']==bind() and q['boot']!=boot()
    return q
def train(tag,parent,out,goal,minimum=0):
    status(tag)
    first=read(parent.with_suffix('.pt.json'))['step']
    if not (out/'finished.json').is_file():
        assert mem()>(1850000000 if tag=='replay' else 2470000000) and not out.exists(),(mem(),out)
        child(out.parent/(tag+'.log'),['extend.py',tag,parent,out,goal,minimum])
    proof=read(out/'finished.json')
    t=rows(out);step=proof['step'];p=Path(proof['checkpoint'])
    assert step>=goal and (minimum or step==goal)
    assert proof['counters']['optimizer_updates']==step and not proof['counters']['smoke']
    assert proof['method']=='SH' and proof['phase']=='formal' and proof['origin']==read(START.with_suffix('.pt.json'))['origin']
    assert read(out/'effective_protocol.json')['start_step']==first
    assert [v['step'] for v in t]==list(range(first+1,step+1))
    assert all(v['shadow_active'] and v['shadow_objective']=='domain' and math.isfinite(v['loss']) and v['raw']%5!=4 and v['memory_peak_mib']>0 for v in t)
    assert all((v['stats'].get('surface_arm')=='D')==(v['camera_name']==CAMS[2]) for v in t)
    valid=[v for v in t if v['stats'].get('surface_target',0)>0]
    if len(t)>100:
        assert len(valid)>.1*len(t)
        assert any(v['stats'].get('surface_opacity_grad_l2',0)>0 for v in valid)
        assert not any(v['stats'].get('surface_free_loss',0) for v in valid)
        assert {v['camera_name'] for v in t}==set(CAMS)
    audit=[v for v in t if v['stats'].get('front_target',0)>0]
    assert all(v['camera_name']=='CAM_FRONT' and all(math.isfinite(x) for k,x in v['stats'].items() if k.startswith('front_') and isinstance(x,(int,float))) for v in audit)
    assert audit and any(v['stats'].get('front_free_opacity_grad_l2',0)>0 for v in audit)
    assert any(v['stats'].get('front_free_loss',0)>0 for v in audit)
    state=read(LEGACY/'records/run.json')['stages']['10k']
    old=OLD_RUN/'10k/job/formal_SH'
    assert sha(old/'steps.jsonl')==state['log']
    assert trace(t)==trace(rows(old)[first-5000:step-5000])
    if minimum:assert proof['training_cuda_event_seconds']>=600
    rt=read(out/'roundtrip.json')
    assert rt['parent']==read(parent.with_suffix('.pt.json'))['sha256'] and rt['step']==first
    assert read(out/'transform.json')['float32_equal']
    assert p.parent==out and p.name==f'complete_{step:06}.pt'
    info=verify(p,step)
    tr=hashlib.sha256(json.dumps(trace(t),sort_keys=True).encode()).hexdigest()
    s=dict(front_updates=len(audit),front_target_sum=sum(v['stats']['front_target'] for v in audit),
        front_loss_mean=sum(v['stats']['front_free_loss'] for v in audit)/len(audit),
        first=first+1,last=step,updates=len(t),active=len(valid),draws=tr,peak_mib=max(v['memory_peak_mib'] for v in t),
        cuda_s=proof['training_cuda_event_seconds'],last_loss=t[-1]['loss'],last100=sum(v['loss'] for v in t[-100:])/min(100,len(t)),
        static=t[-1]['static_points'],dynamic=t[-1]['dynamic_points'],checkpoint=str(p),sha256=info['sha256'],parent=str(parent),
        parent_sha256=rt['parent'],roundtrip=rt,proof=sha(out/'finished.json'),log=sha(out/'steps.jsonl'),unique_views=len(set(v['observation_id'] for v in t)))
    save(out/'verified.json',s)
    return t,s,p
def trace(t):
    return [[v[k] for k in ('step','observation_id','pose_timestamp','time_shift')] for v in t]
def export(name,p,root,smoke=False):
    status('preview' if smoke else 'export'+name)
    out=root/('preview' if smoke else 'job/holdout')
    if not (out/'manifest.json').exists():
        assert not out.exists()
        child(root/'export.log',['render.py',name,p,out,'smoke' if smoke else 'formal'])
    d=read(out/'manifest.json')
    digest=verify(p)['sha256']
    assert d['checkpoint']==digest and d['smoke']==smoke and len(d['views'])==(18 if smoke else 117)
    for v in d['views']:
        assert v['held'] and v['raw']%5==4 and sha(out/'pred'/v['output']['file'])==v['output']['sha256']
    assert any(v.get('delete_a9',0)>0 and v['composition_mae']<1e-4 for v in d['views'])
    if not smoke:
        assert read(root/'audit/complete.json')['checkpoint']==read(root/'mass/receipt.json')['checkpoint']==read(root/'appearance/stage.json')['checkpoint']==digest
    return dict(views=len(d['views']),sha256=sha(out/'manifest.json'),valid_psnr=d['mean_valid_psnr'])
def closed(folder,all_states=False):
    # full outputs kept on SSD while needed, closed engineering states verified on cloud
    for p in sorted(folder.rglob('*.pt')):
        if not p.is_symlink() and (p.parent.name=='rolling' or (all_states and p.name.startswith('complete_'))):
            cold(p)
def smoke():
    base=G/'engineering'
    gate=base/'passed.json'
    if not gate.exists():
        a,x,_=train('smoke',START,base/'smoke',5111,635)
        cut=base/'smoke/complete_005100.pt'
        verify(cut,5100)
        for state in sorted((base/'smoke').rglob('*.pt')):
            if state!=cut and not state.is_symlink() and (state.parent.name=='rolling' or state.name.startswith('complete_')):cold(state)
        until=max(5111,1+next(r['step'] for r in a[100:] if r['stats'].get('front_free_loss',0)>0))
        b,y,last=train('replay',cut,base/'replay',until)
        reference=a[100:until-5000]
        assert trace(reference)==trace(b) and len(b)==until-5100
        drift=max(abs(u['loss']-v['loss']) for u,v in zip(reference,b))
        aux=max(abs(u['stats'].get('front_free_loss',0)-v['stats'].get('front_free_loss',0)) for u,v in zip(reference,b))
        assert drift<=.002 and aux<=.0002,(drift,aux)
        preview=export('engineering',last,base,True)
        data=dict(identity=gpu(),primary=x,replay=y,updates=x['updates']+y['updates'],max_loss_difference=drift,max_front_difference=aux,preview=preview,
           engineering_only=True,sources=files(),initial=PIN)
        save(gate,data)
    data=read(gate)
    assert data['identity']==gpu() and data['sources']==files() and data['primary']['cuda_s']>=600 and data['initial']==PIN
    status('cold_smoke')
    closed(base,True)
    return sha(gate)
def run():
    q=ready()
    assert mem()>2470000000
    mount()
    with LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dev=gpu()
        save(G/'identity.json',dev)
        gate=smoke()
        p=START
        for n,k in [('F10',10000)]:
            root=G/n;job=root/'job'
            dst=job/'formal_SH'
            assert dev==gpu() and q==ready() and sha(G/'engineering/passed.json')==gate
            if not (job/'complete.json').exists():
                t,s,p=train(n,p,dst,k)
                assert s['updates']==5000 and s['unique_views']>=470
                if n=='F10':
                    warm=rows(G/'engineering/smoke')
                    assert trace(t[:100])==trace(warm[:100])
                assert {q.name for q in (dst/'reset').glob('*_before.json')}==({f'{j:06d}_before.json' for j in (6000,9000)} if n=='F10' else {'012000_before.json'})
                closed(dst)
                assert mem()>840000000
                ev=export(n,p,root)
                save(job/'complete.json',dict(s,name=n,training_updates=k,hardware=dev,evaluation=ev,smoke_sha=gate,finished=time.time()))
            else:p=Path(read(job/'complete.json')['checkpoint'])
            status('closed'+n)
            closed(dst)
        assert gpu()==dev and q==ready()
        save(G/'completed.json',dict(gpu=dev,updates=5000,smoke=gate,checkpoints={n:sha(G/n/'job/complete.json') for n in ('F10',)},time=time.time()))
        status('complete')
if __name__=='__main__':run()

