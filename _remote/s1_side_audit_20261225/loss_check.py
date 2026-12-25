"""CPU only. Original S1 masked SSIM+L1 and static gradient routing, synthetic leaf activations, real training labels."""
from pathlib import Path
import hashlib, json, ast, os, math, sys, io
from types import SimpleNamespace
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np, cv2, torch
import torch.nn.functional as F
from road_rgb import static_road_term
torch.set_num_threads(1)
assert __debug__ and not torch.cuda.is_available()
A=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
B=W/'S1_front3_vehicle_box_only_20261210'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0,str(B/'engine'))
from utils.loss_utils import create_window
def extract(path,names):
    tree=ast.parse(path.read_text())
    tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]
    assert len(tree.body)==len(names)
    exec(compile(tree,str(path),'exec'),globals())
extract(B/'base_code/pair_losses.py',('masked_photo','erode'))
extract(B/'code/train.py',('routing_backward',))
extract(B/'engine/utils/paper_losses.py',('sparse_inverse_depth_loss',))
def adjoint(cam,select,extra):
    base=torch.full_like(cam.original_image,.502)
    static=SimpleNamespace(**{k:torch.nn.Parameter(base.clone() if k=='_features_dc' else torch.zeros(())) for k in ('_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation')})
    static.get_xyz=torch.zeros(1,3)
    env=torch.nn.Linear(1,1,bias=False)
    with torch.no_grad():env.weight.fill_(.01)
    b=SimpleNamespace(static=static,handoff=None,env=env)
    dynamic=torch.nn.Parameter(torch.tensor(0.))
    screen=torch.nn.Parameter(torch.zeros(2,3))
    joint=static._features_dc+dynamic+screen.sum()
    only=static._features_dc+env.weight[0,0]
    p=dict(render_s=only,render=joint,viewspace_points=screen)
    gt=cam.original_image*cam.valid
    full=(joint*cam.valid-gt).abs().mean()
    routed=masked_photo(only,gt,cam.bg)+masked_photo(joint,gt,cam.bg)
    if extra:routed=routed+static_road_term(p,cam,select)
    routing_backward(full,routed,env.weight.square().sum(),b,p)
    return [static._features_dc.grad,env.weight.grad,dynamic.grad,screen.grad]
def main():
    out=read(A/'records/road.json')
    assert sha(A/'road_rgb.py')==out['model']
    cfg=read(B/'config_C.json')
    assert cfg['neg_fov'] and cfg['hybrid_lambda_static_rgb']==1.
    actors=cfg['dynamic_actor_ids']
    path=Path(cfg['front3_views'])
    assert sha(path)==cfg['front3_views_sha256']
    obs={(v['raw'],v['camera']):v for v in read(path)}
    applied=[]
    for name,h in out['masks'].items():
        raw,c=name[:-4].split('_',1)
        i=int(raw); assert i%5!=4 and c in ['CAM_FRONT_RIGHT','CAM_FRONT_LEFT']
        p=Path(out['folder'])/name
        assert sha(p)==h
        m=torch.from_numpy(np.unpackbits(np.load(p)).astype(bool).reshape(320,480))
        if i not in (0,38,118,133,193):continue
        v=obs[i,c]
        def image(k):
            assert sha(v[k])==v['input_sha256'][k]
            return cv2.imread(v[k],-1)
        o=image('instance');ok=image('valid')>0
        s=np.load(v['semantic'])
        assert sha(v['semantic'])==v['input_sha256']['semantic']
        car=np.isin(o,actors)&np.isin(s,np.arange(13,19))
        bg=(o==0)&(s<=10)&ok
        valid=torch.from_numpy(ok&(bg|car))[None]
        assert not torch.any(valid&m)
        # On the eligible set any native static confidence weights multiply zero.
        gt=torch.tensor(np.ascontiguousarray(image('image')[:,:,::-1])).permute(2,0,1).float()/255.
        cam=SimpleNamespace(raw=i,camera_name=c,original_image=gt,valid=valid,bg=torch.from_numpy(bg).float()[None])
        old=adjoint(cam,m,False); new=adjoint(cam,m,True)
        assert all(torch.equal(a,b) for a,b in zip(old[1:],new[1:]))
        assert torch.equal(old[0][:,~m],new[0][:,~m])
        assert not old[0][:,m].count_nonzero() and torch.isfinite(new[0]).all()
        assert new[0][:,m].count_nonzero()==int(m.sum())*3
        applied.append(dict(raw=i,camera=c,pixels=int(m.sum()),added_gradients=int(new[0][:,m].count_nonzero())))
    assert len(applied)==10 and len(out['masks'])==320
    scale=float(np.linalg.norm(np.loadtxt(B/'inputs/transform_matrix.txt')[:3,0]))
    depth=[]
    for target in (10.,20.,0.):
        z=torch.full((1,320,480),scale*15,requires_grad=True)
        gt=torch.zeros_like(z);gt[0,120,240]=target*scale
        loss=sparse_inverse_depth_loss(z,gt)*.1*math.exp(-5000/8000)
        loss.backward()
        depth.append(float(z.grad[0,120,240])*scale)
    assert depth[0]>0 and depth[1]<0 and depth[2]==0
    # Verify step-zero diffuse color initialization on all six runs.
    init=[]
    for d,arms in [('s1_ablate_20261223',['camera','fov','clock','prior']),('s1_camera_steps_20261223',['pose','readout'])]:
        for arm in arms:
            root=W/d/arm
            manifest=read(root/'job/formal_R/capture_box_initialization.json')
            road=read(root/'runtime/evidence/road_initialization_latest.json')
            values=np.load(B/'cache/road_map.npz')['rgb'][road['road_ids']]
            n=manifest['rows_after']-len(values)
            x=torch.cat([torch.zeros(n,3),torch.tensor(values,dtype=torch.float32)])
            # Match the archived GPU scalar division by a rounded float32 reciprocal.
            digest=hashlib.sha256(((x-.5)*(np.float32(1.)/np.float32(0.28209479177387814))).numpy().tobytes()).hexdigest()
            assert digest==manifest['retained_parameter_sha256']['f_dc'] and n==427152
            init.append(arm)
    result=dict(source=sha(Path(__file__)),tested=applied,all_masks_verified=320,old_zero_inside=True,unchanged_outside=True,
       unchanged=['joint screen dummy','dynamic leaf','environment leaf'],static_init=dict(verified=init,black=n,road=len(values),sha256=digest),
       simulated_depth_gradient_per_meter_at_15m=dict(near10=depth[0],far20=depth[1],absent=depth[2]),
       scope='Actual masked_photo and routing_backward on CPU, synthetic independent activations and unit confidence on valid static region. No Gaussian training or rasterization.',
       source_hashes={k:sha(B/k) for k in ['base_code/pair_losses.py','base_code/ablation_models.py','base_code/front3_data.py','code/train.py','engine/utils/paper_losses.py','engine/utils/hybrid30k_losses.py','engine/utils/loss_utils.py']})
    (A/'records/loss.json').write_text(json.dumps(result,indent=2)+'\n')
    print(applied,depth,init,digest)
if __name__=='__main__':main()
