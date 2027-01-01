"""Probe the real 597-view adapter with no optimizer, no resume and no checkpoint saves."""
import sys,os,time,json,fcntl,subprocess,tempfile,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
G=H.parent/'s1_geometry_20261231'
sys.path[:0]=[str(H),str(G)]
import child597 as ch
import visibility_runtime as vr
from test_visibility import run
from child597 import J,NS,read,sha
X=J.parent/H.name

def free():
    n=min(shutil.disk_usage(p).free for p in ('/',J,X,H))
    assert n>11000000000
    return n

def check_maps():
    import numpy as np
    total=0;counts=[]
    for k in range(3):
        n=np.zeros(5,dtype='i8')
        for i in range(199):
            if i%50==0:free()
            lab,typ,bins,w,valid,allow=vr.maps(i,k,not k)
            with np.load(J/f'masks/{i:03}_{k}.npz') as z:
                assert np.array_equal(lab.numpy(),z['train'])
            assert ((typ==0)|(lab==255)).all() and (w>=0).all()
            assert ((allow==.5)==(typ==4)).all() and ((allow==.2)==(typ==3)).all()
            n+=np.bincount(typ[w>0].numpy().ravel(),minlength=5)
            total+=1
        counts.append(n.tolist())
    assert total==597
    return dict(train_views=total,counts=counts,manifest=vr.manifest()[1])

def sample(tr,b,i,k,stage):
    torch=tr.torch
    b.set_step(stage)
    cam=b.scene.get(i,vr.CAMS[k]);assert int(cam.raw)==i
    with tr.phase(False,'visibility_gradient'):
        p,hi=tr.dual.paired(b,cam,None)
        assert (hi is None)==(stage<500)
        stats={}
        base=p['render'].sum()*0
        # As in the full trainer, establish the side road mask before route().
        if k:base=tr.add_road_gradient(p,cam,base,stats)
        routed,clean=tr.route(p,cam,base,stats,b,None,False)
        assert clean is None and torch.isfinite(routed)
        u=p['_visibility_term']
        params=[b.dynamic._opacity,b.dynamic._scaling,b.dynamic._xyz,b.dynamic._rotation,
                b.dynamic._features_dc,b.static._xyz,b.static._opacity,b.static._scaling,b.bank.residual,
                *list(b.env.parameters()),p['viewspace_points']]
        params=[q for q in params if q.requires_grad]
        grads=torch.autograd.grad(u,params,retain_graph=True,allow_unused=True)
        assert all(t is None for t in grads[2:])
        norms=[float(t.norm()) for t in grads[:2]]
        assert all(0<x<1e5 for x in norms)
        lab=torch.as_tensor(cam.objects,device='cuda').reshape(1,320,480)
        v,coverage=tr.identity_loss(p,lab,tr.ACTORS)
        assert '_visibility_term' not in p and '_visibility_state' not in p
        # Same identity objective as the trainer. Check backward through the original graph too.
        base=p['render'].mean() if hi is None else hi['render'].mean()
        loss=base+v*b.args.lambda_identity*min(1.,stage/b.args.editable_identity_ramp_end)
        gradients=torch.autograd.grad(loss,[b.dynamic._opacity,b.dynamic._scaling,b.static._opacity],allow_unused=False)
        assert all(torch.isfinite(t).all() for t in gradients)
        torch.cuda.synchronize()
        return dict(raw=i,cam=k,rgb=480 if hi is None else 960,loss=float(loss.detach()),norms=norms,
                    outside_shape_gradients=0,targets=stats['visibility_pixels'],pos=stats['visibility_pos'],
                    negative=stats['visibility_free'],free=free(),peak=torch.cuda.max_memory_allocated())

def main(gpu):
    free();run()
    assert (J/'scale25/PAUSE_AFTER_STAGE').is_file()
    assert os.environ['CUDA_VISIBLE_DEVICES']==('0' if gpu else '')
    record=dict(code={n:sha(H/n) for n in ['check_adapter.py','visibility_runtime.py','policy.py','test_visibility.py']},
                frozen=read(J/'review20/F20.json')['checkpoint'],manifest=vr.manifest()[1])
    if not gpu:record.update(check_maps())
    with ch.SLOT.open('rb') as fd,tempfile.TemporaryDirectory(dir=X) as tmp:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert __debug__ and not vr.torch.cuda.is_initialized()
        if gpu:assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        p=Path(tmp)
        tr=ch.bind(p)
        vr.install(tr)
        assert tr.visibility_evidence==record['manifest'] and not tr.torch.cuda.is_initialized()
        if gpu:
            assert tr.torch.cuda.device_count()==1
            cli=NS(method='R',phase='warmup',until=0,resume=None,shared=False,evaluate_only=True,
                   shadow_objective='domain',shadow_geometry='R',checkpoint_only=False,full_interface=False)
            start=time.monotonic()
            scene,b,_,counters,origin,n,_=tr.setup(cli,p,write_restore_probe=False)
            assert n==counters['optimizer_updates']==0 and not origin['pretrained_C_parameters_used']
            assert len(scene.getTrainCameras())==597 and not tr.VAL
            tracked=[b.static._xyz,b.dynamic._xyz,b.dynamic._opacity,b.dynamic._scaling,b.bank.residual]
            versions=[t._version for t in tracked]
            results=[]
            for i,k,stage in [(58,2,1),(154,0,499),(172,1,500),(135,2,501)]:
                results.append(sample(tr,b,i,k,stage));print(results[-1],flush=True)
            assert versions==[t._version for t in tracked] and not b.dynamic.optimizer.state
            assert not list(p.rglob('*.pt')) and counters['optimizer_updates']==0
            record.update(rows=results,updates=0,seconds=time.monotonic()-start,
                          device=tr.torch.cuda.get_device_name(0),origin=origin['mode'])
    dest=X/('gpu_check.json' if gpu else 'cpu_check.json')
    dest.write_text(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
    print('PASS',record,flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['--cpu'],['--gpu'])
    main(sys.argv[1]=='--gpu')
