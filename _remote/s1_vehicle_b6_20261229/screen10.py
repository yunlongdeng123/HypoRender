"""Measure isolated alpha and the same 100-draw screen gradients at 10K, holding weights fixed."""
import screen as mod
from screen import B,J,c,z,sha,read,save,torch,time,sys,os
def run(tag,attempt):
    assert c.f.boot()==os.environ['EXPECTED_BOOT'] and torch.cuda.is_available()
    assert tag in ('Z10','U10') and attempt.isalnum()
    folder=z.J/'scale_z/10000/eval' if tag=='Z10' else J/'score/U10'
    manifest=read(folder/'manifest.json')
    path=(z.J if tag=='Z10' else J)/'scale_z/10000/run/complete_010000.pt'
    digest=sha(path)
    assert manifest['step']==10000 and manifest['status']=='PASS' and manifest['views']==117
    assert digest==manifest['checkpoint']==read(path.with_suffix('.pt.json'))['sha256']
    trace=z.J/'coord/trials/z1/job/formal_SH/steps.jsonl'
    events=[mod.json.loads(line) for line in trace.read_text().splitlines()[2100:2200]]
    assert len(events)==100 and len(set(v['camera_name'] for v in events))==3
    out=J/'screen'/attempt/tag
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    torch.set_num_threads(1)
    with c.e.slot():
        b,actors,guard=c.restore(path,10000,out)
        params=[b.dynamic._xyz,b.dynamic._opacity,b.dynamic._scaling,b.static._xyz,b.static._opacity,b.bank.residual]
        refs=[v._version for v in params]
        with guard(True,'screen_probe'),torch.enable_grad():
            examples=mod.isolated(b,out)
            metrics=mod.probe(b,actors,events)
            if tag=="U10":
                from tail_actor import audit
                audit(b,tag,out)
        torch.cuda.synchronize()
        assert b.step==10000 and refs==[v._version for v in params] and all(v.grad is None for v in params)
    assert digest==sha(path)
    save(B/f'screen_{tag}.json',dict(**metrics,examples=examples,order=[480,960],windows=[4101,4200],checkpoint=digest,boot=c.f.boot(),
        updates=0,draws_sha=sha(trace),source=sha(__file__),elapsed=time.monotonic()-started,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        inputs={p.name:sha(p) for p in [B/'screen.py',z.B6/'dual.py',z.B6/'native_rgb.py',z.R/'base_code/pair_losses.py',mod.Path(c.__file__)]},
        contract='10K frozen, same draws and native loss used as at 5K. Screen gradients only, no updates.'))
    print(tag,metrics['actors']['a17'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])

if __name__=='__main__' and sys.argv[1]=='U10':
    assert (B/'tail_actor_U10.json').is_file()
    prior=B.parent/'s1_vehicle_knn_20261229/tail_actor_L10.json'
    assert sha(prior)=='50d23c4b1f40bc2d63ed3c9ff6c912bdabedf298139995a1cf785c8622c7c0e4'
    m=read(prior)
    assert m['tag']=='L10' and m['status']=='PASS' and m['training_only'] and len(m['rows'])==6
    assert m['checkpoint']=='7e80f5a3cd871f4cf956935dd12a9ff15823a92913a45d2d53798558f70bbd98'
