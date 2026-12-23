"""Exercise S1's real CPU-compatible loader, actor bank, sampler, priors and rays."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from assemble import *
from types import SimpleNamespace
import numpy as np,torch
from scipy.spatial import cKDTree
sys.path.insert(0,str(R/'code'))
import train
from omegaconf import OmegaConf
from views065 import Physical,CAMERAS,is_front
from utils.hybrid30k_runtime import CameraSampler,camera_id
from scene.waymo_calibration import selected_camera_indices,read_named_camera_calibration
from editable_models import TrackBank
from plyfile import PlyData
from scene.paper_sgcm import create_sgcm_controller
from pair_witness import build_witnesses
from components import ReceiverShadow
from shadow_objectives import ShadowEvidence
from scene.hybrid_sgcm_helpers import freeze_training_views
import diff_gaussian_rasterization as native


def init(args,bank):
    root=R/'inputs'
    assert selected_camera_indices(args)==[0]
    poses=[]
    hashes={}
    for raw in range(199):
        key=f'0065{raw:03d}'
        for f in [f'calib/{key}.txt',f'pose/{key}.txt',f'image/image_0/{key}.png',
                  f'dynamic_image/dynamic_image_0/{key}.png',f'sky/sky_0/{key}.png',
                  f'mask/mask_0/Annotations/{key}.png',f'velodyne/{key}.bin']:
            assert (root/f).stat().st_size>0,f
        hashes[f'{raw:03d}']=sha(Path(args.editable_observations)/f'observations/{raw:03d}.json')
        K,L=read_named_camera_calibration(root/f'calib/{key}.txt',[0])
        poses.append((np.loadtxt(root/f'pose/{key}.txt')@np.linalg.inv(L[0]))[:3])
    from scene.waymo_loader2 import transform_poses_pca
    _,transform,_=transform_poses_pca(np.stack(poses),fix_radius=args.fix_radius)
    tf_error=float(np.max(np.abs(transform-bank.transform)))
    assert tf_error<1e-7,tf_error
    def load(p):
        v=PlyData.read(str(p))['vertex'].data
        r=np.rint((v['nx']+1.98)/.02).astype(int)
        assert ((r%5!=4)&(r>=0)&(r<199)).all(),p
        return np.stack([v[k] for k in 'xyz'],1).astype('d')
    st=load(root/'points3d.ply')
    dyn=np.concatenate([load(root/f'points3d_dynamic_{i:03d}.ply') for i in bank.actor_ids])
    d,_=cKDTree(dyn).query(st,k=1,distance_upper_bound=.1,workers=1)
    seed=st[d>=.1]@transform[:3,:3].T+transform[:3,3]
    keep=seed[~bank.reject_static(seed)]
    road=np.load(R/'cache/road_map.npz')
    j=np.flatnonzero((road['views']>=2)&(road['rmse_m']<.12))
    j=j[np.linspace(0,len(j)-1,min(16384,len(j))).astype(int)]
    x=road['xyz'][j]
    x=x[~bank.reject_static(x)]
    before=np.concatenate([keep,x]).astype('f')
    mask=np.load(args.capture_box_mask)
    selection=read(Path(args.capture_box_receipt))
    assert sha(args.capture_box_mask)==selection['native_mask_sha256']
    deviation=float(abs(before-mask['xyz_model']).max())
    assert deviation<=1e-6
    clean=np.flatnonzero(~mask['remove'])
    assert len(clean)==443079 and hashlib.sha256(clean.tobytes()).hexdigest()==selection['kept_lineage_i64_sha256']
    return dict(static=len(st),dynamic=len(dyn),initial=len(before),removed=int(mask['remove'].sum()),
                final=len(clean),roads=len(x),seed_max_abs=deviation,transform_max_abs=tf_error,
                holdout_seed_rows=0,obs_binding=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest())


def main():
    assert __debug__ and not torch.cuda.is_available()
    torch.set_num_threads(1)
    args=OmegaConf.load(R/'config_C.json')
    b=TrackBank(args,device='cpu')
    data=Physical(args,b.transform,'cpu')
    print('bank loaded',len(b.actor_ids),flush=True)
    seeds=init(args,b)
    print('Initialization',seeds,flush=True)
    samples=[];front=[];blocked=0;drift=[];errors=[];fallback=[];by_vehicle={}
    for r in range(199):
        for k,name in enumerate(CAMERAS):
            test=r%5==4
            if test:
                try:data.camera(r,name,supervision=True)
                except ValueError:blocked+=1
                else:raise AssertionError('leakage')
            c=data.camera(r,name,supervision=True,evaluation=test)
            p,q,av=b.pose(c.timestamp)
            assert torch.equal(av,b.available[r]) and torch.equal(q,b.base_quaternions[r])
            p0,q0=b.base_pose(c.timestamp)
            assert torch.equal(p,p0)
            assert is_front(c)==(k==0) and not c.legacy_front
            old=g_old[r,name]['model_timestamp']
            op,oq,oa=b.pose(-1.98+.02*r if k==0 else old)
            fallback.append(int((av!=oa).sum()))
            sel=av&oa
            if sel.any():drift+=((p[sel]-op[sel]).norm(dim=-1)/b.scale).tolist()
            z=c.pts_depth[0]
            y,x=torch.nonzero(z,as_tuple=True)
            assert torch.all(c.valid_pixels[0,y,x]) and not torch.any(c.sky_mask[0,y,x])
            at=torch.arange(0,len(x),25)
            y,x=y[at],x[at]
            P=torch.stack([(x+.5-c.cx)/c.fx,(y+.5-c.cy)/c.fy,torch.ones_like(x)],1)*z[y,x,None]
            world=P@c.c2w[:3,:3].T+c.camera_center
            clip=world@c.full_proj_transform[:3]+c.full_proj_transform[3]
            uv=(clip[:,:2]/clip[:,3:]+1)*torch.tensor([240,160])-.5
            err=(uv-torch.stack([x,y],1)).abs().max().item()
            errors.append(err)
            assert err<.01,(r,k,err)
            if r in [0,45,78,118,145,198]:
                ray=c.get_world_directions()[:,y,x].T
                torch.testing.assert_close(ray,torch.nn.functional.normalize(world-c.camera_center),rtol=0,atol=5e-6)
            if test:continue
            samples.append(SimpleNamespace(image_path=c.image_path,image_name=c.image_name,offset_world=None,
                raw=r,camera_name=name,world_view_transform=c.world_view_transform,full_proj_transform=c.full_proj_transform,
                timestamp=c.timestamp,image_width=480,image_height=320))
            if k==0:front.append(c)
            for i in b.actor_ids:
                key='a'+str(i-1)
                row=by_vehicle.setdefault(key,[0,0,0,0])
                m=(c.objects==i);n=int(m.sum());cnt=int((m&(z.numpy()>0)).sum())
                row[0]+=n;row[1]+=cnt;row[2]+=int(n>=30);row[3]+=int(n>=30 and cnt==0)
                if n:assert av[b.index[i]],(r,k,i)
    assert blocked==117 and len(samples)==480 and len(front)==160
    print('all packets',max(errors),flush=True)
    b.enabled_residual=True
    t=front[56].timestamp
    p,q,_=b.pose(t)
    (p.sum()+q.sum()).backward()
    assert torch.isfinite(b.residual.grad).all()
    assert torch.nonzero(b.residual.grad.abs().sum((1,2))).flatten().tolist()==[b.train_lookup[t.raw]]
    assert torch.isfinite(b.regularization())
    b.enabled_residual=False
    prev=[SimpleNamespace(image_path='image_0/x' if c.camera_name==CAMERAS[0] else 'images/x',
            image_name=f'0065{c.raw:03d}' if c.camera_name==CAMERAS[0] else c.image_name) for c in samples]
    first=CameraSampler(0,samples);ref=CameraSampler(0,prev)
    assert first.ids==ref.ids
    for step in range(960):
        c,s=first.select(samples,.5,.02)
        v,u=ref.select(prev,.5,.02)
        assert camera_id(c)==camera_id(v) and s==u
        if step==599:
            saved=first.capture()
            first=CameraSampler(0,samples)
            first.restore(saved)
    assert first.steps==960
    # S1's actual plane/guard and road witness builder on CPU, using the verified
    # post-filter seed count for lineage bookkeeping only, no Gaussian fit.
    dummy=SimpleNamespace(get_xyz=torch.empty((seeds['final'],3)))
    guard=create_sgcm_controller(str(R/'inputs'),args,training_views=samples,gaussians=dummy)
    assert len(freeze_training_views(samples))==480
    def witness_inputs():
        for cam in samples:
            yield data.camera(cam.raw,cam.camera_name,supervision=True)
    witness,wr=build_witnesses(SimpleNamespace(getTrainCameras=witness_inputs),args,guard)
    print('witness',wr['witness_pixels'],wr['frames'],flush=True)
    assert wr['witness_pixels']>0 and all(r%5!=4 for r in witness)
    shadow=ShadowEvidence(R,'cpu')
    module=ReceiverShadow(np.load(R/'cache/road_map.npz')['plane'],b.scale,b.actor_ids,'cpu')
    totals=[]
    for c in front:
        z=shadow.target(c.raw)
        road=np.load(R/f'cache/road_target_{c.raw:03d}.npz')
        assert len(road['ids'])>0
        totals.append(len(z['ids']))
    assert sum(totals)>0
    result=dict(seed=seeds,sampler_exact=960,sampler_restore_after=600,grad_raw=t.raw,train=480,test=117,
        blocked_holdouts=blocked,project_unproject_max_px=max(errors),roster_disagreements_with_old=sum(fallback),
        shift_m_p50_p95=np.percentile(drift,[50,95]).tolist(),witness=wr,shadow_targets=sum(totals),
        by_vehicle=by_vehicle,source=sha(A/'test065.py'),assembly=sha(D/'assembly.json'),gpu_calls=0,updates=0,
        module=native.__file__,cpu=True)
    save(D/'test065.json',result)
    print('passed',wr['frames'],wr['witness_pixels'],sum(fallback))


if __name__=='__main__':
    g_old={(v['raw'],v['camera']):v for v in read(Path(read(R/'config_C.json')['front3_views']))}
    main()

