"""CPU target and differentiability check. The raster surrogate is not a CUDA smoke."""
import os,sys,json,hashlib,types
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
import torch,numpy as np
from types import SimpleNamespace as NS
import loss as l
torch.set_num_threads(1)
R=l.STATIC.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def camera(i):
    with np.load(R/f'cache/camera_{i:03}.npz') as f:
        return NS(camera_name='CAM_FRONT',legacy_front=True,image_width=480,image_height=320,raw=i,
            joint_data=dict(accepted_labels=f['accepted_labels']),pts_depth=torch.from_numpy(f['depth']))
def mass(a):return a*torch.cat((a.new_ones(1),1.-a[:-1])).cumprod(0)
def validate():
    dt=[]
    for i in l.DATA:
        ix,z=l.targets(camera(i),l.metadata['scale'],'cpu')
        assert len(ix)==len(z)>0
        edges,good,early=l.kernel.windows(z)
        tau=.15+.025*z
        hi=torch.cat([edges,edges.new_full((1,),torch.inf)])
        margin=(z-tau)-hi[early.long().sum(0)-1]
        assert (margin>=0).all() and (good&early).sum()==0
        dt.extend((margin/tau).tolist())
    assert len(dt)==4486
    return dict(active=len(l.DATA),count=len(dt),boundary_shortfall_over_tolerance=np.percentile(dt,[0,50,95,100]).tolist(),
        raw65_to95=sum(len(v) for k,v in l.DATA.items() if 65<=k<=95),
        max_depth_replay_m=max(row['replay_error_m'] for row in l.metadata['rows'].values()),
        road_behind_actor_m=np.percentile(l.table[:,2]-l.table[:,3],[0,50,95,100]).tolist())
def gradient():
    cr=camera(8)
    scale=l.metadata['scale']
    ix,z=l.targets(cr,scale,'cpu')
    assert len(ix)==1
    dep=z+(.15+.025*z)*torch.tensor([-3.,-2.,0.,2.,3.])
    feat=torch.zeros((5,23));feat[:,-2]=dep*scale;feat[:,-1]=1.
    screen=torch.zeros((5,3),requires_grad=True)
    static_color=torch.ones((5,3),requires_grad=True)
    vehicle=torch.tensor(.2,requires_grad=True)
    routed=torch.tensor(.123,dtype=torch.double,requires_grad=True)
    def raster(cam,args,degree,state,retain):
        assert cam is cr and not retain and degree==3 and 'means2D' not in state
        assert state['features'].shape==(5,24) and not state['features'].requires_grad
        assert not state['colors_precomp'].requires_grad and state['shs'] is None
        hist=mass(state['opacities'])@state['features'].double()
        return None,hist[:,None,None].expand(24,320,480),None,None
    def model(v):
        static=NS(_opacity=v,_features_dc=static_color,active_sh_degree=3)
        b=NS(scale=scale,args={},step=5101,static=static,dynamic=NS(_opacity=vehicle))
        st=dict(opacities=v,means3D=torch.zeros(5,3),features=feat,colors_precomp=static_color)
        p=dict(_surface_state=st,static_alpha=mass(v).sum().expand(1,320,480),viewspace_points=screen)
        return p,b
    def fn(v):
        p,b=model(v)
        return l.objective(p,cr,b,ix,z,raster)[0]
    v=torch.tensor([.25,.3,.65,.42,.1],dtype=torch.double,requires_grad=True)
    assert torch.autograd.gradcheck(fn,v)
    module=types.ModuleType('pair_render');module.raster=raster;sys.modules['pair_render']=module
    p,b=model(v)
    stats={}
    out=l.add_front(p,cr,routed,stats,b)
    assert p['_surface_state']['features'] is feat and p['_surface_state']['colors_precomp'] is static_color
    assert v.grad is None and screen.grad is None and routed.grad is None
    out.backward()
    expected=.05*(.25+.75*.3)**2
    assert abs(out.item()-routed.item()-expected)<1.e-12
    assert stats['front_free_opacity_grad_l2']>0 and stats['front_disconnected_inputs']==3
    assert (v.grad[:2]>0).all() and (v.grad[2:]==0).all()
    assert routed.grad.item()==1 and all(a.grad is None for a in (screen,vehicle,static_color))
    assert fn(torch.tensor([0.,0.,.3,.9,1.],dtype=torch.double,requires_grad=True)).item()==0.
    for name in ('CAM_FRONT_LEFT','CAM_FRONT_RIGHT'):
        assert l.add_front({},NS(camera_name=name),routed,{},b) is routed
    assert l.add_front({},camera(0),routed,{},b) is routed
    try:l.add_front({},NS(camera_name='CAM_FRONT',raw=9),routed,{},b)
    except ValueError:pass
    else:raise AssertionError('held raw')
    return dict(gradcheck=True,original_grad_unchanged=True,raw8_example=stats,
         opacity_gradient=v.grad.tolist(),zero_on_surface_and_beyond=True,side_and_empty_noop=True,held_rejected=True)
def main():
    assert __debug__
    trace=l.W/'s1_d_scale_20261227/10k/job/formal_SH/steps.jsonl'
    rows=[v for v in map(json.loads,trace.open()) if v['camera_name']=='CAM_FRONT' and v['raw'] in l.DATA]
    calendar=dict(log=sha(trace),active=len(rows),targets=sum(len(l.DATA[v['raw']]) for v in rows),
                  first=rows[0]['step'],first_after_5100=next(v['step'] for v in rows if v['step']>5100))
    result=dict(status='PASS_CPU_ONLY',files={p:sha(l.HERE/p) for p in ['build.py','loss.py','check.py','targets.json']},
        targets=validate(),gradient=gradient(),calendar=calendar)
    out=l.HERE/'check.json'
    out.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
    print(result)
if __name__=='__main__':main()
