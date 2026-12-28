"""CPU-only analytic checks of depth routing; no renderer binary, data or parameters loaded."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
from types import SimpleNamespace
import sys,hashlib,ast,json,math
import torch
torch.set_num_threads(1)
from layer_depth import MODES,groups,readout,prediction,compact_moments
assert __debug__ and not torch.cuda.is_initialized()
HERE=Path(__file__).resolve().parent
R=Path('/root/autodl-tmp/_wsjob/s1_h35_20261227/coord/D/runtime')
B=HERE.parent
def load(p):
    spec=spec_from_file_location(p.stem,p)
    m=module_from_spec(spec);sys.modules[m.__name__]=m;spec.loader.exec_module(m)
    return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
paper=load(R/'engine/utils/paper_losses.py')
hybrid=load(R/'engine/utils/hybrid30k_losses.py')
config=read(R/'config_C.json')
scale=read(B/'side/manifest.json')['model_units_per_m']
roster=config['dynamic_actor_ids']
assert config['depth_blend_mode']==0 and config['paper_lambda_depth']==.1 and config['lidar_decay']==1
assert abs(config['editable_raster_unit_scale']*scale-1)<1e-6
sparse=paper.sparse_inverse_depth_loss
def source_readout(pkg,args):
    # Run only the unmodified depth expression inside base_loss.
    src=(R/'base_code/pair_losses.py').read_text()
    block=src[src.index("    depth=pkg['depth']"):src.index("    if not hasattr(cam,'_pair_nps')")]
    ns={}
    exec("def native(pkg,alpha,args):\n"+block+"    return depth\n",ns)
    return ns['native'](pkg,pkg['alpha'],args)
def compare_depth_slots():
    shape=(1,320,480)
    p=torch.linspace(.04,.95,shape[-1]*shape[-2],dtype=torch.float32).reshape(shape).requires_grad_()
    z=(p.detach()+.12).requires_grad_()
    target=.45*torch.ones_like(z)
    target[:,:,1::3]=0.
    target[0,0,1]=float('nan')
    a=torch.tensor([3,12,488,11417,73832,153599])
    ids=torch.tensor([4,4,18,4,18,18])
    records=groups(a,ids,roster,z.numel())
    assert (target.view(-1)[a]>0).all()
    assert prediction(z,records,'scene',{}) is z
    assert all(prediction(z,{},mode,{}) is z for mode in MODES)
    for badpix,badids in [([3,3],[4,18]),([3],[999]),([-1],[4]),([153600],[4])]:
        try:groups(torch.tensor(badpix),torch.tensor(badids),roster,z.numel())
        except ValueError:pass
        else:raise AssertionError('invalid cache accepted')
    native=source_readout(dict(alpha=p,depth=z),SimpleNamespace(depth_blend_mode=0))
    assert torch.equal(readout(z,p),native)
    full=sparse(native,target)
    g0=torch.autograd.grad(full,(z,p),retain_graph=True)
    ratio=.1*hybrid.lidar_decay_factor(1200,1.)
    assert abs(ratio-.1*math.exp(-1200/8000))<1e-14
    other=torch.full_like(z,.53,requires_grad=True)
    old=target.clone()
    same=prediction(native,records,'actor',{},lambda a:(z,p))
    assert torch.equal(native,same) and torch.equal(sparse(same,target),full)
    t=torch.zeros_like(p,dtype=torch.bool);t.view(-1)[a]=True
    rec={}
    for mode in MODES[1:]:
        x=prediction(native,records,mode,dict(dynamic_depth=other,dynamic_alpha=p.detach()),
                     lambda actor:(other,p.detach()))
        v=sparse(x,target)
        gz,gp,gother=torch.autograd.grad(v,(z,p,other),retain_graph=True)
        assert torch.equal(x[~t],native[~t]) and torch.equal(gz[~t],g0[0][~t]) and torch.equal(gp[~t],g0[1][~t])
        assert torch.count_nonzero(gz[t])==torch.count_nonzero(gp[t])==0
        assert torch.count_nonzero(gother[~t])==0 and torch.count_nonzero(gother[t])==len(a)
        assert torch.count_nonzero(gz[~(target>0)])==0
        assert all(torch.isfinite(v).all() for v in (gz,gp,gother))
        manual=(1/(x[t]+1e-5)-1/(target[t]+1e-5)).abs().sum()/320/480
        isolated=sparse(x,torch.where(t,target,torch.zeros_like(target)))
        torch.testing.assert_close(manual,isolated,rtol=1e-6,atol=1e-10)
        rec[mode]=dict(changed=int((x!=native).sum()),non_target_grad_changes=int((gz[~t]!=g0[0][~t]).sum()),
                       target_grad_from_composite=int((gz[t]!=0).sum()),single_term=float(isolated.detach()))
    torch.testing.assert_close(old,target,rtol=0,atol=0,equal_nan=True)
    return dict(native_depth_exact=True,identical_moments_reproduce_native_loss=True,full_denominator=153600,lambda_step1200=ratio,by_mode=rec)

def fake_raster(cam,args,degree,st,retain):
    # Synthetic one-ray front-to-back test. Check that compacting preserves row order
    # and leaves geometry and alpha differentiable. No CUDA raster validation here.
    assert not retain and st['features'].shape==(2,2)
    assert st['mask'].all() and st['features'].is_contiguous()
    assert torch.equal(st['features'][:,0],st['means3D'][:,2])
    assert torch.equal(st['features'][:,1],torch.ones_like(st['features'][:,1]))
    op=st['opacities'].reshape(-1)
    weights=torch.stack((op[0],(1-op[0])*op[1]))
    feat=weights@st['features']
    return None,feat.reshape(2,1,1),None,None
def compact_test():
    x=torch.tensor([6.,7.,10.,11.],dtype=torch.double,requires_grad=True)
    a=torch.tensor([.7,.4,.5,.6],dtype=torch.double,requires_grad=True)
    owner=torch.tensor([18,4,4,4])
    active=torch.tensor([True,True,True,False])
    tag=torch.stack([(owner==j).double() for j in [0]+roster],1)
    means=torch.stack((x*0,x*0,x*scale),1)
    f=torch.cat((means.new_zeros((4,4)),tag,means[:,2:3],means.new_ones((4,1))),1)
    st=dict(features=f,mask=active,means3D=means,opacities=a[:,None],scales=means*0+1,rotations=means.new_ones(4,4))
    cam=SimpleNamespace(image_width=1,image_height=1)
    b=SimpleNamespace(static=SimpleNamespace(active_sh_degree=1),args=None)
    m,p=compact_moments(st,4,roster,cam,b,fake_raster)
    loss=sparse(readout(m,p),torch.full_like(m,8*scale))
    dx,da=torch.autograd.grad(loss,(x,a))
    for t in [dx,da]:
        assert (t[[0,3]]==0).all() and (t[[1,2]]!=0).all() and torch.isfinite(t).all()
    assert abs(float(p.detach())-.7)<1e-10
    assert abs(float((m/p).detach())/scale-(.4*7+.3*10)/.7)<1.e-9
    assert torch.equal(active,torch.tensor([True,True,True,False]))
    return dict(z_grad=dx.tolist(),opacity_grad=da.tolist(),foreign_or_inactive_changed=False)
def example():
    # Full-image normalization and native weight retained for each of 4 single rays.
    values={}
    n=320*480
    prev=.1*math.exp(-1200/8000.)
    for mode in MODES:
        x=torch.tensor([7.5,.5,12.,.5,16.],dtype=torch.double,requires_grad=True)
        zv,a,z2,b,zs=x
        scene=(zv*a+(1-a)*(b*z2+(1-b)*zs))*scale
        dynamic=(zv*a+(1-a)*b*z2)*scale
        one=lambda t:t.reshape(1,1,1)
        out=prediction(one(readout(scene,torch.ones_like(a))),{4:torch.tensor([0])},mode,
                       dict(dynamic_depth=one(dynamic),dynamic_alpha=one(a+(1-a)*b)),
                       lambda i:(one(zv*a*scale),one(a)))
        term=prev*sparse(out,torch.full_like(out,8*scale))/n
        g,=torch.autograd.grad(term,x)
        values[mode]=dict(predicted_m=float(out.detach())/scale,weighted_dL_d_target_z_m=g[0].item(),
                          weighted_dL_d_target_alpha=g[1].item(),weighted_dL_d_other_z_m=g[2].item(),
                          weighted_dL_d_static_z_m=g[4].item())
    assert values['scene']['weighted_dL_d_static_z_m']!=0
    assert values['vehicles']['weighted_dL_d_static_z_m']==0
    assert values['vehicles']['weighted_dL_d_other_z_m']!=0
    assert values['actor']['weighted_dL_d_other_z_m']==0
    assert values['actor']['weighted_dL_d_target_z_m']>0 and values['actor_conditional']['weighted_dL_d_target_z_m']<0
    assert abs(values['actor_conditional']['weighted_dL_d_target_alpha'])<1e-15
    for conditional in (True,False):
        z=torch.tensor(0.,requires_grad=True);a=torch.tensor(0.,requires_grad=True)
        v=readout(z,a,conditional)
        assert torch.isfinite(v) and abs(v.item()-900)<.001
    return values

def main():
    meta=read(B/'side/manifest.json')
    n=sum(v['views'] for c in meta['cameras'].values() for v in c['actors'].values())
    paths=[Path(__file__),HERE/'layer_depth.py',B/'side/manifest.json',B/'supervision.py']
    paths.extend(R/p for p in ['config_C.json','code/train.py','code/rendering.py','code/common.py',
                 'base_code/editable_models.py','base_code/pair_render.py','base_code/pair_losses.py',
                 'engine/utils/paper_losses.py','engine/utils/hybrid30k_losses.py'])
    cuda=Path('/root/autodl-tmp/drivingeditor_repro/deps/diff-gaussian-rasterization')
    paths.extend(cuda/p for p in ['cuda_rasterizer/config.h','cuda_rasterizer/backward.cu','rasterize_points.cu'])
    out=dict(status='CPU_SYNTHETIC_ONLY',checks=compare_depth_slots(),compact=compact_test(),
             example=dict(target_z_m=8.,actor_z_m=7.5,actor_alpha=.5,second_z_m=12.,second_alpha=.5,background_z_m=16.,background_alpha=1.,
                          observation='One isolated ray; analytic gradients of existing depth term with original area and step 1200 schedule.',modes=example()),
             schedule=dict(side_pixels=meta['combined']['targets'],affected_views=meta['combined']['views'],actor_views=n,
                           expected_extra_actor_passes_per_480_view_cycle=n,expected_extra_union_passes=0),
             source_sha256={str(p):sha(p) for p in paths})
    assert not torch.cuda.is_initialized()
    data=(json.dumps(out,indent=1,allow_nan=False)+'\n').encode()
    path=HERE/'cpu.json'
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)
    print(json.dumps({k:v for k,v in out.items() if k!='source_sha256'},indent=1));print(sha(path))
if __name__=='__main__':main()

