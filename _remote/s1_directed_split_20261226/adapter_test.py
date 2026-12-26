"""CPU only. Check masks and adjoint routing with the exact S1 routing function."""
import ast
from types import SimpleNamespace as NS
from median_depth import *
torch.set_num_threads(1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    rt=Path('/root/autodl-tmp/_wsjob/s1_road_fov_20261225/road/runtime/code')
    assert sha(rt/'train.py')=='cdb257522652503253dc84a7bb8bd0bf7f10e579725b3ad1ec42987df4831ff8'
    assert sha(rt/'rendering.py')=='3e12a940324cfd14c5f250e2948aaf69561f4516a468663a3a095219f9c964bb'
    src=(rt/'train.py').read_text()
    line="if not historical_front(cam):routed=add_road_gradient(p,cam,routed,stats)"
    assert src.count(line)==1 and 'routing_backward(loss,non_rgb+routed,env_loss,b,p)' in src
    # Compile the single insertion without touching the actual training source.
    future='from median_depth import add_median_depth\n'+src.replace(line,line+'\n            routed=add_median_depth(p,cam,routed,stats,b)')
    compile(future,'<test_only>','exec')
    f=next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='routing_backward')
    scope=dict(torch=torch)
    exec(compile(ast.Module(body=[f],type_ignores=[]),'<unchanged S1 adjoint>','exec'),scope)
    masks=json.loads(read(ROOT.parent/'s1_side_audit_20261225/records/road.json',spec['masks']))
    examples=0;refused=0;pixel=0
    for i in range(199):
        if i%5==4:
            try:data(i)
            except ValueError:refused+=1
            else:raise AssertionError('validation access')
            continue
        ix,z=data(i)
        k=f'{i:03}_{CAM}.npy'
        mask=torch.from_numpy(np.unpackbits(np.load(io.BytesIO(read(Path(masks['folder'])/k,masks['masks'][k])))).reshape(320,480)>0)
        assert mask.reshape(-1)[ix].all()
        pixel+=len(ix)
        if i==133:demo=ix,z,mask,i
        examples+=1
    assert (examples,refused,pixel)==(160,39,spec['totals']['n'])
    ix,z,mask,i=demo;scale=.023
    def compare(on):
        s=torch.nn.Parameter(torch.tensor(.25))
        actor=torch.nn.Parameter(torch.tensor(.625))
        env=torch.nn.Linear(1,1,bias=False)
        with torch.no_grad():env.weight.fill_(.5)
        screen=torch.zeros((2,3),requires_grad=True);screen.retain_grad()
        state=NS(get_xyz=[1],_xyz=s,**{k:torch.nn.Parameter(torch.zeros(1)) for k in ['_features_dc','_features_rest','_opacity','_scaling','_rotation']})
        b=NS(handoff=None,static=state,env=env,scale=scale,step=1000)
        a=torch.ones((1,320,480))*.85
        dense=torch.zeros_like(a);dense.reshape(-1)[ix]=z
        dep=(dense+s+screen[0,0])*a*scale
        p=dict(viewspace_points=screen,static_alpha=a,static_depth=dep)
        cam=NS(camera_name=CAM,raw=i,_road_color_only=(mask,int(mask.sum()),i,CAM),valid_pixels=~mask)
        stats={}
        loss=actor.square()+s.square()+screen.sum()+env.weight.sum()
        routed=s.square()+screen.sum()
        if on:routed=add_median_depth(p,cam,routed,stats,b)
        for c in ('CAM_FRONT','CAM_FRONT_LEFT'):
            assert add_median_depth({},NS(camera_name=c),routed,{},b) is routed
        scope['routing_backward'](loss,routed,env.weight.sum(),b,p)
        return dict(s=float(s.grad),actor=float(actor.grad),env=float(env.weight.grad),screen=screen.grad.tolist(),stats=stats)
    a,b=compare(False),compare(True)
    diff=b['s']-a['s']
    assert diff>0 and b['stats']['median_valid']==len(z)
    assert a['actor']==b['actor'] and a['env']==b['env'] and a['screen'][1]==b['screen'][1]
    assert abs(b['screen'][0][0]-a['screen'][0][0]-diff)<2.e-6
    # Check the analytic depth sign, finite differences, weak coverage and an off-target pixel.
    ix=torch.tensor([1,2,3])
    z=torch.tensor([10.,20.,20.],dtype=torch.double)
    alpha=torch.tensor([1.,.5,.5,.01],dtype=torch.double)
    base=(torch.tensor([1.,10.25,19.75,21.],dtype=torch.double)*alpha*scale).requires_grad_()
    def value(t):return term(dict(static_depth=t,static_alpha=alpha),ix,z,scale,1000)[0]
    g=torch.autograd.grad(value(base),base)[0]
    assert g[0]==g[3]==0 and g[1]>0 and g[2]<0
    eps=1e-7
    fd=torch.stack([(value(base+j*eps)-value(base-j*eps))/(2*eps) for j in torch.eye(4,dtype=torch.double)])
    err=float((g-fd).abs().max())
    assert err<1e-7
    result=dict(source=sha(Path(__file__)),adapter=sha(ROOT/'median_depth.py'),base=sha(rt/'train.py'),targets=MANIFEST,
        cpu_only=True,synthetic=True,training_times=examples,holdout_refusals=refused,pixels=pixel,raw=i,reference=a,proposed=b,
        delta_static=diff,grad_fd_error=err,training_updates=0,enabled=False)
    (ROOT/'records/adapter.json').write_text(json.dumps(result,indent=1)+'\n')
    print(result)
if __name__=='__main__':main()
