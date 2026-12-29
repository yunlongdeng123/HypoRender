"""Recheck the original engineering branch against the formal Q05 seed. No models are deserialized and no GPU operations are performed."""
from audit import *
import fcntl
with (Y/'recovery.lock').open('a') as op:
    fcntl.flock(op,fcntl.LOCK_EX)
    witness()
    m=read(F/'stage.json')
    assert sha(B/'extend/driver.py')==m['controller']
    drv=load_module('joint_driver',B/'extend/driver.py')
    drv.ENGINE=Path(m['gate_path']).parent
    assert sha(Path(m['gate_path']))==m['gate']
    gate=drv.validate_gate('low',drv.seal(),m['hardware'])
    export=load_module('joint_bindings',drv.CAP.with_name('bindings.py'))
    groups={}
    histories=[]
    for kind in ['smoke','replay']:
        folder=drv.ENGINE/('low_'+kind)
        q=read(folder/'receipt.json')
        p=drv.SEED if kind=='smoke' else drv.ENGINE/'low_smoke/run/complete_005100.pt'
        assert q['parent']==read(p.with_suffix('.pt.json'))['sha256']
        assert q['pins']==m['pins'] and q['hardware']==m['hardware']
        assert all(q[k]==v for k,v in read(folder/'stage.json').items())
        assert drv.pass_lr(folder,q)==q['lr']
        x=drv.verified(folder,q,p,'low',kind,5111)
        histories.append(x)
        root=folder/'run'
        for name,key in [('verified_z.json','child_record'),('finished.json','proof'),('request_z.json','request')]:assert sha(root/name)==q[key]
        rr=read(root/'roundtrip.json')
        states={}
        for path in drv.snapshots(folder,q):
            meta=read(path.with_suffix('.pt.json'))
            assert meta['bytes']==path.stat().st_size and meta['sha256']==sha(path)
            if path.name=='restore_probe_complete.pt':
                assert meta['sha256']==rr['restored']
            else:
                assert q['states'][str(meta['step'])]==meta['sha256']
            states[path.name]=meta['sha256']
        groups[kind]=dict(verified_states=states,iterations=q['updates'],restore=rr['equal'],cuda_s=q['cuda_s'],receipt=sha(folder/'receipt.json'))
        if kind=='replay':
            assert q['evaluation']==drv.check_eval(folder,q)
            ev=export.verify(folder/'eval','low_replay',full=True)
            assert ev['checkpoint']==q['sha256'] and ev['optimizer_updates']==0 and ev['views']==9
            groups[kind]['views']=ev['views']
    a,b=histories
    band=a[100:111]
    assert len(band)==len(b)==gate['replayed']==11
    assert all(x[k]==y[k] for x,y in zip(band,b) for k in ['step','camera_name','raw','observation_id','pose_timestamp','time_shift','static_points','dynamic_points'])
    err=max(abs(x['loss']-y['loss']) for x,y in zip(band,b))
    assert err==gate['max_loss_abs'] and err<=.002
    result=dict(status='PASS_INDEPENDENT_ENGINEERING_REPLAY_AUDIT',source_sha256=sha(__file__),base_sha256=sha(A/'audit.py'),
       source_gate=m['gate'],replay_absolute_error=err,matched_steps=len(b),groups=groups,new_optimizer_updates=0,new_gpu_runs=0)
    witness()
    save(Y/'engineering_q10.json',result)
    print('PASS',sha(Y/'engineering_q10.json'),err)

