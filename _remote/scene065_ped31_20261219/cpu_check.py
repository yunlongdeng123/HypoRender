"""No CUDA calls, raster kernel or optimizer step. Exercise the real S1 merge and split."""
import sys,json,os,io,resource,inspect,math,hashlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from core.spec import BASE,ROOT,RUNTIME,verify
from core.person import Person,CAMS,visible,isolate,protect_view,read
from initial import guard,road_color
from evaluation.baseline import get
from evaluation.ped31_eval import STAGES

def row_fixture():
    xyz,ids,reject,stats=guard.seed_mask(BASE)
    _,_,rows,before,after,_=road_color.plan(BASE)
    n=len(before)
    class Rows:
        def __init__(self):
            self.get_xyz=torch.from_numpy(xyz)
            self.research_uid=torch.from_numpy(ids)
            self._sgcm_lineage_ids=self.research_uid.clone()
            self.optimizer=SimpleNamespace(state={})
            self.surgery=None
            self._features_dc=torch.zeros((len(xyz),1,3))
            self._features_dc[-n:,0]=torch.from_numpy(before)
        def prune_points(self,drop):
            for k in ('get_xyz','research_uid','_sgcm_lineage_ids','_features_dc'):
                setattr(self,k,getattr(self,k)[~drop])
    s=Rows()
    guard.clean_static(s,BASE)
    report=road_color.clean_color(s,BASE)
    assert torch.equal(s._features_dc[-n:,0],torch.from_numpy(after))
    assert torch.equal(s.get_xyz,torch.from_numpy(xyz[~reject]))
    assert not torch.any(s._features_dc[:-n])
    return dict(removed=int(reject.sum()),sh0_changed=len(rows),road_verified=n,zero_sh=report['zero_sh'])

def run():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('mask GPU explicitly for CPU checks')
    key=verify()
    torch.set_num_threads(1)
    static=guard.verify(BASE)
    static['cpu_row_fixture']=row_fixture()
    sys.path[:0]=[str(RUNTIME/'code'),str(ROOT/'initial')]
    import masks
    import train
    from utils.graphics_utils import getProjectionMatrixCenterShift
    from core.review import review
    assert Path(train.__file__).resolve()==RUNTIME/'code/train.py'
    cfg=json.loads((RUNTIME/'config_C.json').read_bytes())
    trans=np.loadtxt(RUNTIME/'inputs/transform_matrix.txt')
    rows={(v['raw'],v['camera']):v for v in json.loads(Path(cfg['front3_views']).read_bytes())}
    person=Person(trans,'cpu')
    init=io.BytesIO()
    torch.save(person.capture(),init)
    q=Person(trans,'cpu')
    init.seek(0)
    state=torch.load(init,map_location='cpu',weights_only=False)
    q.restore(state)
    assert not q.opt.state and not person.opt.state
    saved=state.pop('tag')
    try:q.restore(dict(state,tag=-1))
    except ValueError:pass
    else:raise ValueError('wrong checkpoint tag accepted')
    report=dict(binding=key,static=static,torch=torch.__version__,loaded_native_entry=True,
        smoke_done=False,optimizer_updates=0,gpu_launches=0,training_times=len(person.ranges),
        owner_tag=saved,one_sweep_points=len(person.base),body_parameters=sum(p.numel() for p in person.parameters()),
        initialized_state_reload=True,checkpoint_mismatch_rejected=True,
        adjacency_pairs=len(person.temporal),correspondences=sum(len(v[0]) for v in person.temporal.values()))
    status=Counter()
    deltas=[]
    with torch.no_grad():
        for r in range(199):
            world=person.world(r)
            status[world[2] if world else 'no_visual_support' if r in person.active else 'absent']+=1
            with person.edited(active=False):assert person.world(r) is None
            if world is None:continue
            x,c,m=world
            assert torch.isfinite(x).all() and torch.isfinite(c).all() and torch.equal(person.world(r)[0],x)
            assert torch.equal(q.world(r)[0],x) and torch.equal(q.world(r)[1],c)
            with person.edited(translation_m=(.4,0,0)):
                delta=person.world(r)[0]-x
                err=abs(torch.norm(delta,dim=1)/person.scale-.4).max()
                deltas.append(float(err))
            assert torch.equal(person.world(r)[0],x)
    assert max(deltas)<1e-4 and not set(person.keys)&set(range(4,199,5))
    report.update(render_modes=dict(status),translation_error_m=max(deltas),raw_delete_recover=199)
    def camera(r,name,legacy=False):
        cam=masks.view(BASE,r,name,rows[r,name],cfg['dynamic_actor_ids'],legacy)
        cam.world_view_transform=torch.as_tensor(cam.world_view_transform,dtype=torch.float32)
        cam.pts_depth=torch.from_numpy(cam.pts_depth.copy())[None]
        cam.full_proj_transform=cam.world_view_transform@getProjectionMatrixCenterShift(.01,1000,cam.cx,cam.cy,cam.fx,cam.fy,480,320).T
        return cam
    def packet(r,name):
        cam=camera(r,name)
        d=dict(means3D=3,features=23,colors_precomp=3,opacities=1,scales=3,rotations=4)
        d={k:torch.empty(0,n) for k,n in d.items()}
        d.update(mask=torch.zeros(0,dtype=torch.bool),shs=None,cov3D_precomp=None)
        a=person.append(cam,d)
        assert a['features'].shape[1]==23 and not torch.any(a['features'][:,4:-2])
        assert a['mask'].ndim==1 and len(a['mask'])==len(a['means3D'])
        with person.edited(active=False):assert person.append(cam,d) is d
        e=get(r,name,edges=True)
        assert e['reference'].shape==e['before'].shape==(320,480,3)
        x=a['means3D']
        h=torch.cat((x,torch.ones_like(x[:,:1])),1)@cam.full_proj_transform
        xy=((h[:,:2]/h[:,3:].clamp_min(1e-8)+1)*x.new_tensor([240,160])-.5)
        idx=xy.round().long()
        inside=a['mask']&(idx>=0).all(1)&(idx<idx.new_tensor([480,320])).all(1)
        assert name=='CAM_FRONT' or not inside.any()
        result=dict(visible_projection=int(inside.sum()),measured=int((e['support']>0).sum()))
        if r in person.ranges and name=='CAM_FRONT':
            result['pixel_hits']=int((e['support'][idx[inside,1],idx[inside,0]]>0).sum())
            assert result['pixel_hits']>=.95*len(idx)
        return result
    report['stages']={}
    with torch.no_grad():
        for stage,raws in [(k,STAGES[k]) for k in ('four','sequence','holdout','a27','edge','edge_clip','edge_val')]:
            packet_rows=[dict(raw=r,camera=c,**packet(r,c)) for r in raws for c in CAMS]
            report['stages'][stage]=dict(views=len(packet_rows),val_views=sum(x['raw']%5==4 for x in packet_rows),
                                       front=[x for x in packet_rows if x['camera']=='CAM_FRONT'])
    # Differentiability fixture, NOT a renderer or training update. Test the native
    # loss paths and detach barriers on a small analytic splat field.
    grads={}
    for r in STAGES['four']+STAGES['edge']:
        cam=camera(r,'CAM_FRONT',True)
        protect_view(cam)
        cam.original_image=torch.zeros(3,320,480)
        x,c,_=person.world(r)
        a=c[:,7].mean().expand(1,320,480)
        synthetic=dict(render=c[:,3:6].mean(0)[:,None,None].expand(3,320,480),alpha=a,
                 feature=a.new_zeros(21,320,480),viewspace_points=x.detach().requires_grad_(True))
        pairs,stats=isolate(person,cam,synthetic)
        if pairs:
            assert all(torch.isfinite(g).all() for _,g in pairs)
            grads[r]=dict(supervised=stats['ped_pixels'],norm=stats['ped_grad_norm'])
        else:grads[r]=dict(supervised=0,norm=0)
    assert sum(r['norm']>0 for r in grads.values())>=2
    try:person.objective(SimpleNamespace(raw=39),{})
    except RuntimeError:pass
    else:raise ValueError('holdout target reached train loss')
    assert not person.opt.state and not any(p.grad is not None for p in person.parameters())
    assert not torch.cuda.is_initialized()
    report.update(status='CPU_CHECKS_PASSED',analytic_loss_fixture=grads,holdout_loss_blocked=True,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    folder=ROOT/'checks';folder.mkdir(exist_ok=True)
    (folder/'cpu.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    print(json.dumps({k:v for k,v in report.items() if k not in ('stages','static')}))
if __name__=='__main__':run()
