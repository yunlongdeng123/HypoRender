"""One exclusive GPU. Validate smoke, 10K to 15K, render reference and trial, then close."""
from fixed import *
import fcntl
def gpu():
    def smi(what):
        return subprocess.check_output(['nvidia-smi','--query-'+what,'--format=csv,noheader'],text=True).strip()
    assert not smi('compute-apps=pid')
    return dict(gpu=smi('gpu=uuid,name,memory.total'),boot=boot())
def files():
    return {str(p.relative_to(A)):sha(p) for p in [A/k for k in ('fixed.py','extend.py','dual.py','native_depth.py','native_rgb.py','native_eval.py','records/rgb_check.json','reset_probe.py','render.py','launch.py','start.sh','geometry/mass.py','colors/capture.py')]}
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
        assert mem()>3150000000 and not out.exists(),(mem(),out)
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
    assert all(v['stats']['rgb_width']==960 and v['stats']['rgb_height']==640 for v in t)
    assert all(all(math.isfinite(v['stats'][k]) for k in ['rgb_loss','rgb_static','rgb_env','screen_combined']) for v in t)
    if len(t)>100:
        for k in ['screen_static_hr','screen_dynamic_hr','screen_static_lr']:
            assert any(v['stats'][k]>0 for v in t),k
    baseline=rows(SCALE/'15k/job/formal_SH')[first-10000:step-10000]
    assert trace(t)==trace(baseline)
    for u,v in zip(t,baseline):
        for k in ['median_target','surface_target','road_added_pixels']:
            assert u['stats'].get(k)==v['stats'].get(k),(u['step'],k)
    valid=[v for v in t if v['stats'].get('surface_target',0)>0]
    if len(t)>100:
        assert len(valid)>.1*len(t)
        assert any(v['stats'].get('surface_opacity_grad_l2',0)>0 for v in valid)
        assert not any(v['stats'].get('surface_free_loss',0) for v in valid)
        assert {v['camera_name'] for v in t}==set(CAMS)
    if minimum:assert proof['training_cuda_event_seconds']>=600
    rt=read(out/'roundtrip.json')
    assert rt['parent']==read(parent.with_suffix('.pt.json'))['sha256'] and rt['step']==first
    assert read(out/'transform.json')['float32_equal']
    assert p.parent==out and p.name==f'complete_{step:06}.pt'
    info=verify(p,step)
    tr=hashlib.sha256(json.dumps(trace(t),sort_keys=True).encode()).hexdigest()
    s=dict(first=first+1,last=step,updates=len(t),active=len(valid),draws=tr,peak_mib=max(v['memory_peak_mib'] for v in t),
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
    h=G/'hires'/('smoke' if smoke else 'H15')/'manifest.json'
    assert h.is_file()
    assert len(list((h.parent/'depth').glob('*.json')))==(4 if smoke else 18)
    if smoke:
        child(root/'score.log',['native_eval.py','score','smoke'])
    d=read(out/'manifest.json')
    digest=verify(p)['sha256']
    assert d['checkpoint']==digest and d['smoke']==smoke and len(d['views'])==(18 if smoke else 117)
    for v in d['views']:
        assert v['held'] and v['raw']%5==4 and sha(out/'pred'/v['output']['file'])==v['output']['sha256']
    assert any(v.get('delete_a9',0)>0 and v['composition_mae']<1e-4 for v in d['views'])
    if not smoke:
        assert read(root/'audit/complete.json')['checkpoint']==read(root/'mass/receipt.json')['checkpoint']==read(root/'appearance/stage.json')['checkpoint']==digest
    return dict(native_sha=sha(h),views=len(d['views']),sha256=sha(out/'manifest.json'),valid_psnr=d['mean_valid_psnr'])
def closed(folder,all_states=False):
    # full outputs kept on SSD while needed, closed engineering states verified on cloud
    for p in sorted(folder.rglob('*.pt')):
        if not p.is_symlink() and (p.parent.name=='rolling' or (all_states and p.name.startswith('complete_'))):
            cold(p)
def smoke():
    base=G/'engineering'
    gate=base/'passed.json'
    if not gate.exists():
        a,x,_=train('smoke',START,base/'smoke',10111,635)
        cut=base/'smoke/complete_010100.pt'
        verify(cut,10100)
        b,y,last=train('replay',cut,base/'replay',10111)
        assert trace(a[100:111])==trace(b) and len(b)==11
        drift=max(abs(u['loss']-v['loss']) for u,v in zip(a[100:111],b))
        assert drift<=.002,drift
        preview=export('engineering',last,base,True)
        data=dict(identity=gpu(),primary=x,replay=y,updates=x['updates']+y['updates'],max_loss_difference=drift,preview=preview,
           engineering_only=True,sources=files(),initial=PIN)
        save(gate,data)
    data=read(gate)
    assert data['identity']==gpu() and data['sources']==files() and data['primary']['cuda_s']>=600 and data['initial']==PIN
    status('smoke_passed')
    return sha(gate)
def run():
    q=ready()
    assert mem()>3150000000
    mount()
    with LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dev=gpu()
        save(G/'identity.json',dev)
        gate=smoke()
        p=START
        reference=G/'hires/D15/manifest.json'
        if not reference.exists():
            status('D15_export')
            child(G/'reference.log',['native_eval.py','render','D15',CONTROL])
        assert reference.is_file()
        assert len(list((G/'hires/D15/depth').glob('*.json')))==18
        for n,k in [('15k',15000)]:
            root=G/n;job=root/'job'
            dst=job/'formal_SH'
            assert dev==gpu() and q==ready() and sha(G/'engineering/passed.json')==gate
            if not (job/'complete.json').exists():
                t,s,p=train(n,p,dst,k)
                assert s['updates']==5000 and s['unique_views']>=470
                if n=='15k':
                    warm=rows(G/'engineering/smoke')
                    assert trace(t[:100])==trace(warm[:100])
                assert {q.name for q in (dst/'reset').glob('*_before.json')}==({f'{j:06d}_before.json' for j in (6000,9000)} if n=='10k' else {'012000_before.json'})
                ev=export(n,p,root)
                save(job/'complete.json',dict(s,name=n,training_updates=k,hardware=dev,evaluation=ev,smoke_sha=gate,finished=time.time()))
            else:p=Path(read(job/'complete.json')['checkpoint'])
            status('closed'+n)
            assert read(job/'complete.json')['draws']==read(SCALE/'15k/job/complete.json')['draws']
        assert gpu()==dev and q==ready()
        save(G/'completed.json',dict(gpu=dev,updates=5000,control=sha(reference),smoke=gate,checkpoints={n:sha(G/n/'job/complete.json') for n in ('15k',)},time=time.time()))
        status('complete')
if __name__=='__main__':run()

