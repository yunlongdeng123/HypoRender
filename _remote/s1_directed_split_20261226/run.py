"""One cold load. Keep the split attached only for evaluation and gate the optional short clip."""
import sys,os,subprocess,fcntl,time,json,shutil
from pathlib import Path
from types import SimpleNamespace
K=Path(__file__).resolve().parent
E=K.parent/'s1_a3_visibility_20261225'
sys.path.insert(0,str(E))
import probe,anchor as m
F=m.W/K.name
P='/root/autodl-tmp/envs/hyporender-cpu/bin/python'
def verify():
    pin=m.read(K/'records/fit.json')
    q=m.read(K/'records/check.json')
    assert pin['plan']==q['plan']==m.sha(F/'plan.npz') and q['allow_gpu']
    for path,digest in pin['source'].items():assert m.sha(path)==digest
    old=m.read(m.REC/'p01.json')
    assert old['source']==m.sha(E/'probe.py') and old['inputs']==m.sha(m.REC/'pre.json')
    assert pin['checkpoint']==q['reference']==old['checkpoint']==m.PIN
    for name,meta in m.read(m.REC/'pre.json')['views'].items():
        assert meta['sha']==m.sha(m.H/'pre'/(name+'.npz'))
    for name,meta in old['views'].items():assert meta['sha']==m.sha(m.H/'p01'/(name+'.npz'))
    assert shutil.disk_usage(F).free>2_000_000_000
    return {f:m.sha(K/f) for f in ['run.py','split_gpu.py','paired.py','records/fit.json','records/check.json','train_check.py']}
def run():
    import torch,split_gpu
    torch.set_num_threads(2)
    spec=m.read(K/'records/frozen.json')
    assert spec['code']==verify() and spec['boot']!=m.boot()
    iso=m.pin()
    with iso.L.LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hw=iso.L.hardware()
        print(hw,flush=True)
        _,r=iso.setup('road')
        sys.path.insert(0,str(r/'code'))
        import train,source_transform
        from phase_barrier import phase
        job=m.ROOT/'job'
        old=m.read(job/'complete.json')
        assert old['sha256']==m.PIN and m.sha(job/'holdout/manifest.json')==old['evaluation']['sha256']
        manifest={(v['raw'],v['camera']):v for v in m.read(job/'holdout/manifest.json')['views']}
        cli=SimpleNamespace(method='SH',phase='formal',until=5000,resume=str(m.FILE),shared=False,evaluate_only=True,
            shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
        tic=time.monotonic()
        load=F/('load_'+m.boot())
        load.mkdir()
        try:scene,b,_,counts,_,step,_=train.setup(cli,load,write_restore_probe=False)
        finally:source_transform.reset('road','split_'+m.boot())
        assert step==5000 and not counts['smoke'] and b.shadow_enabled and b.bank.enabled_residual
        assert b.handoff is None and not b.args.neg_fov
        assert m.read(r/'evidence/actor_roster.json')['4']=='FDoqPvKui7wiOzIdTqqYiw'
        loaded=time.monotonic()-tic
        original=b.dynamic
        prep=m.read(m.REC/'pre.json')
        def export(stage,tag,adapter):
            result={}
            folder=F/tag
            folder.mkdir()
            with torch.no_grad(),phase(True,'split_'+tag):
                for i,k in m.pairs(stage):
                    item=probe.export(b,i,k,stage,folder,prep,manifest)
                    assert item['active']==(adapter['a3_after'] if adapter else 73242)
                    result[f'{i:03}_{k}']=item
            torch.cuda.synchronize()
            report=dict(tag=tag,stage=stage,checkpoint=m.PIN,hardware=hw,updates=0,
                inputs=m.sha(m.REC/'pre.json'),source=m.sha(E/'probe.py'),views=result,
                load_s=loaded,total_s=time.monotonic()-tic,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                adapter=adapter,seal=m.sha(K/'records/frozen.json'))
            m.save(folder/'complete.json',report)
            print(tag,len(result),report['total_s'],flush=True)
        adapter=split_gpu.attach(b,F/'plan.npz')
        assert adapter['plan_sha256']==spec['plan'] and adapter['parents']==spec['count']
        export('probe','probe',adapter)
        res=subprocess.run([P,'-Bu',str(K/'paired.py'),'--quick'],capture_output=True,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        if res.returncode:raise RuntimeError(res.stderr)
        decision=json.loads(res.stdout)
        assert decision['pass']==m.read(K/'records/paired.json')['gate']['pass'] and not decision['self_test']
        print('GATE',decision,flush=True)
        if decision['pass']:export('clip','clip_split',adapter)
        split_gpu.detach(b)
        assert b.dynamic is original and b.step==step
        if decision['pass']:export('clip','clip_road',None)
        assert iso.verify('road')==m.BUILD and spec['code']==verify()
        m.save(K/'records/gpu.json',dict(hardware=hw,adapter=adapter,updates=0,checkpoint=m.PIN,
            gate=decision,views=17+78*decision['pass'],peak_mib=torch.cuda.max_memory_allocated()/2**20,wall_s=time.monotonic()-tic,
            seal=m.sha(K/'records/frozen.json')))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:
        import verify_run
        assert not Path('/dev/nvidia0').exists()
        m.pin()
        code=verify()
        pin=m.read(K/'records/fit.json')
        m.save(K/'records/frozen.json',dict(code=code,plan=pin['plan'],boot=m.boot(),count=pin['chosen'],base=m.PIN))
        print('preflight',pin['chosen'],m.sha(K/'records/frozen.json'))
    else:run()
