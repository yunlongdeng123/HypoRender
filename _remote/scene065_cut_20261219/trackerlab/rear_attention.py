"""Paired UniAD diagnostic. Never changes the camera tensor, world, or original adapter."""
import ast,os,sys,subprocess as sp
from preflight import D,U,J,read,sha,need,dump,messages,F
src=U/'repo/projects/mmdet3d_plugin/uniad/modules/spatial_cross_attention.py'
order=['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']

def hook(enabled,counts):
    def before(layer,args,kw):
        mask=kw['bev_mask']
        need(mask.ndim==4 and mask.shape[0]==layer.num_cams==6 and mask.shape[1]==1,'camera axis or batch')
        active=mask.any(-1)
        counts.append([int(active[:3].sum()),int(active[3:].sum()),int((active[:3].any(0)&active[3:].any(0)).sum())])
        if enabled:
            filtered=mask.clone()
            filtered[3:]=False
            return args,dict(kw,bev_mask=filtered)
    return before

def cpu():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    torch.set_num_threads(1)
    tree=ast.parse(src.read_text())
    layer,=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SpatialCrossAttention']
    fn,=[n for n in layer.body if getattr(n,'name','')=='forward']
    fn.decorator_list=[]
    env={'torch':torch}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'),env)
    class Local(torch.nn.Module):
        forward=env['forward']
        def __init__(self):
            super().__init__()
            self.num_cams=6
            self.embed_dims=2
            self.output_proj=self.dropout=torch.nn.Identity()
        def deformable_attention(self,query,value,**kw):
            return value[:,:1].expand_as(query)
    # Query 0 sees a front and a rear camera, query 1 only a front, query 2 only a rear.
    mask=torch.zeros(6,1,3,1,dtype=torch.bool)
    mask[0,0,0]=mask[3,0,0]=mask[1,0,1]=mask[4,0,2]=True
    original=mask.clone()
    actual=[]
    for enable,strong in [(False,1),(True,1),(True,100)]:
        m=Local();c=[]
        m.register_forward_pre_hook(hook(enable,c),with_kwargs=True)
        data=torch.tensor([1.,2.,3.,5.*strong,6.*strong,7.*strong])[:,None,None,None].expand(6,1,1,2)
        y=m(torch.zeros(1,3,2),data,data,bev_mask=mask,reference_points_cam=torch.zeros(6,1,3,1,2))
        need(torch.equal(mask,original) and c==[[2,2,1]],'mask mutated')
        actual.append(y[0,:,0].tolist())
    need(actual==[[3.,2.,6.],[1.,2.,0.],[1.,2.,0.]],'rear leakage')
    dump(D/'rear_attention_test.json',dict(code=sha(D/'rear_attention.py'),upstream=sha(src),
        synthetic=True,original_forward_without_decorator=True,stub_sampler=True,
        observed=actual,torch=torch.__version__,model_forwards=0))
    print(actual)
def pilot(which):
    need(which in ['control','no_rear'] and (D/'rear_attention_test.json').is_file(),'invalid arm')
    need(read(D/'rear_attention_test.json')['upstream']==sha(src),'attention source mismatch')
    need(read(D/'rear_attention_test.json')['code']==sha(D/'rear_attention.py'),'rerun CPU test')
    need((__import__('pathlib').Path('/dev/nvidia0')).is_char_device(),'no GPU')
    need(int(sp.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits']))>=6144,'memory')
    sys.path[:0]=[str(U),str(J/'trackwhy'),str(J)]
    import probe,pose101,serve,world
    pose101.activate()
    agent=serve.Agent()
    need(list(agent.cams)==order,'camera order')
    mod=agent.model.module
    counts=[]
    layers=[z for z in mod.modules() if type(z).__name__=='SpatialCrossAttention']
    need(len(layers)>0,'no matching attention')
    handles=[z.register_forward_pre_hook(hook(which=='no_rear',counts),with_kwargs=True) for z in layers]
    st=probe.install(mod)
    idx=read(D/'inputs.json')
    need(read(F)['code']['trackerlab/inputs.json']==sha(D/'inputs.json'),'history mismatch')
    root=J/idx['case']
    init=read(root/'driver.json')
    need(init==agent.reset(init['token']),'initialization')
    sc=world.Scene()
    states=read(root/'rollout.json')['states']
    verified=read(J/'trackwhy/gpu_recam.json')['steps']
    out=[]
    for q,ref in zip(messages(idx,'actual'),verified):
        i=q['raw']
        counts.clear()
        st.clear()
        st.update(keep=.35,active=.35)
        prediction=agent.run(q)
        need(prediction['bgr_sha256']==ref['bgr'] and i==ref['raw'],'camera pixels')
        need(len(counts)==len(layers) and all(f and b for f,b,_ in counts),'attention coverage')
        row=probe.analyze(sc,states[i],prediction,st)
        if which=='control':
            need(row['emitted']['match_id']==ref['emitted']['match_id'],'control divergence')
            need(abs(row['id0']['score']-ref['id0']['score'])<1e-4,'score divergence')
        out.append(dict(row,visibility=list(counts)))
    need(len(out)==20,'truncated')
    dump(D/('rear_'+which+'.json'),dict(arm=which,source=sha(D/'inputs.json'),code=sha(D/'rear_attention.py'),
         checkpoint=init['weight'],steps=out,closed_loop=False))
if __name__=='__main__':
    if not __debug__:raise ValueError('no -O')
    if len(sys.argv)==1:cpu()
    elif len(sys.argv)==3 and sys.argv[1]=='--gpu':pilot(sys.argv[2])
    else:raise SystemExit('CPU unit check by default. Explicit pilot --gpu control or --gpu no_rear.')
