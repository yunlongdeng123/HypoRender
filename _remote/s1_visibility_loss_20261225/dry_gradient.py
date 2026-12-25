"""Run the student independently of the teacher. No optimizer, no backward on the main graph."""
from isolate import *
from types import SimpleNamespace
import numpy as np
from source_transform import reset
import fcntl

def check(run,query,ordinal=8):
    root,r=setup('road')
    info=read(root/'job/complete.json')
    assert verify('road')==info['hardware']['build']
    p=Path(info['checkpoint'])
    assert info['sha256']==sha(p) and info['training_updates']==5000
    sys.path[:0]=[str(r/'code'),str(A/'teacher/query'),str(A/'teacher/online')]
    import train,torch,online_cache as oc
    from phase_barrier import phase
    from view_query import render_query
    torch.set_num_threads(2)
    curr=read(run/'preview.json')
    receipt=curr['cache']
    assert receipt['student_sha256']==info['sha256']
    manifest=oc.restore(run/'cache',receipt,5000,dry_run=True)
    row=manifest['samples'][ordinal]
    assert row['index']==ordinal and row['raw']==77 and row['camera']=='CAM_FRONT'
    cli=SimpleNamespace(method='SH',phase='formal',until=5000,resume=str(p),
        shared=False,evaluate_only=True,shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    out=run/'grad'
    out.mkdir()
    scene,b,_,counts,_,step,_=train.setup(cli,out,write_restore_probe=False)
    assert step==5000 and not counts['smoke'] and b.shadow_enabled and b.bank.enabled_residual
    names=['_features_dc','_features_rest']
    appearance={'static.'+name:getattr(b.static,name) for name in names}
    checked=[getattr(model,tag) for model in (b.static,b.dynamic) for tag in names+['_xyz','_opacity','_scaling','_rotation']]
    assert all(v.grad is None for v in checked)
    with torch.enable_grad(),phase(True,'dry_gradient'):
        target,masks=oc.load_sample(run/'cache',receipt,step,ordinal,dry_run=True,device='cuda')
        pred=render_query(b,ordinal)['render'].clamp(0,1)
        ref=np.load(query/'student/front'/f'{ordinal:03d}.npz')['rgb']
        err=np.abs(np.rint(pred.detach().cpu().numpy().transpose(1,2,0)*255)-ref)
        assert err.mean()<.1 and err.max()<=3,(err.mean(),err.max())
        loss,grads,count=oc.gradient(pred,target,masks,appearance)
        assert count==row['count'] and count>0 and 0<float(loss)<=1
        norms={k:float(g.norm()) for k,g in grads.items()}
        assert set(norms)==set(appearance) and min(norms.values())>0
    assert all(v.grad is None for v in checked)
    assert sha(p)==info['sha256'] and b.step==step==counts['optimizer_updates']
    receipt=dict(step=step,index=ordinal,checkpoint=info['sha256'],count=count,loss=float(loss),
          gradient_norm=norms,reload_rgb_mae=float(err.mean()),reload_rgb_max=float(err.max()),
          peak_mib=torch.cuda.max_memory_allocated()/2**20,actors_and_static_grads_unmodified=True,
          optimizer_updates=0,preview_sha256=sha(run/'preview.json'),source=sha(Path(__file__)))
    save(run/'gradient.json',receipt)
    print(receipt)
if __name__=='__main__':
    with L.LOCK.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:check(Path(sys.argv[1]),Path(sys.argv[2]))
        finally:reset('road','gradient_'+Path(sys.argv[1]).name)
