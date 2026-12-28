"""Full training-grid target/gradient assertions plus exact CPU replays of the paired losses."""
from types import SimpleNamespace as Bag
import os,sys,resource
import launch as d
from supervision import *
from PIL import Image
from omegaconf import OmegaConf
torch.set_num_threads(1)
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
work=J/'check'
work.mkdir(exist_ok=True)
st=d.c.child()
tr=st['install'](work,work)
from utils import hybrid30k_losses as hy,paper_losses as pl,paper_masks as masks
assert tr.ROOT==R and not torch.cuda.is_available()
st['compiled_export']()
for tag in ('formal_R','formal_SH'):
    sys.argv=d.base.argv(work,tag)
    try:tr.main()
    except RuntimeError as ex:assert 'CUDA' in str(ex)
    else:raise AssertionError('CUDA guard missing')
args=OmegaConf.load(R/'config_C.json')
views={(v['raw'],v['camera']):v for v in read(Path(args.front3_views))}
confidence=torch.load(d.Z/'formal_R/training_confidence.pt',map_location='cpu',weights_only=False)
def view(i,c):
    front=c==CAM[0]
    if front:
        path=R/'inputs/image_0'/f'{65000+i:07}.png'
        with np.load(R/f'cache/camera_{i:03d}.npz') as f:
            dep=torch.from_numpy(f['depth']);lab=f['labels']
        md=masks.load_dynamic_mask(args.source_path,Bag(image_path=path,image_width=480,image_height=320,world_view_transform=torch.eye(4)))
        valid=torch.ones_like(md,dtype=torch.bool)
    else:
        v=views[i,c]
        mask=np.asarray(Image.open(v['valid']))>0
        lab=np.asarray(Image.open(v['instance']))
        sem=np.load(v['semantic'])
        moving=np.isin(lab,list(args.dynamic_actor_ids))&np.isin(sem,np.arange(13,19))
        mask&=moving|((lab==0)&(sem<=10))
        lab=np.where(mask,lab,255).astype('B')
        md=torch.from_numpy((moving&mask).astype('f'))[None]
        valid=torch.from_numpy(mask)[None]
        with np.load(v['depth']) as f:dep=torch.from_numpy(np.where(mask,f['depth'].astype('f')*SCALE,0))[None]
    conf=confidence[f'{i:03d}/{c}']
    assert torch.equal(conf['measured'],((dep>.5*SCALE)&(dep<80*SCALE))[0])
    return Bag(raw=i,camera_name=c,pts_depth=dep,objects=lab,valid_pixels=valid,observed_dynamic_mask=md,
           original_image=torch.full((3,320,480),.45),sky_mask=torch.zeros_like(md)),conf
def grad(loss,x):return torch.autograd.grad(loss,x)[0]
def whole(data):
    table={};operators={k:Overlay(k,data) for k in ['A',*ARMS]}
    pred=torch.full((1,320,480),.51327,requires_grad=True)
    for (i,c),a in data.items():
        front=c==CAM[0]
        cam,conf=view(i,c);labels=torch.as_tensor(cam.objects).long().reshape_as(pred)
        target=cam.pts_depth;orig=target.clone();md=cam.observed_dynamic_mask
        if front:
            weight=tr.erode((labels==0).float(),2).bool().float()*conf['geometry'][None]*conf['measured'][None]
            assert torch.equal(weight.flatten()[a['pix']]>0,torch.from_numpy(a['anchor']))
        else:old_g=grad(pl.sparse_inverse_depth_loss(pred,target),pred)
        for k in ['A',*ARMS]:
            op=operators[k];op.start(cam,1,'cpu');ix=op.ix
            state={'dynamic_alpha':pred,'dynamic_mask':md}
            op.alpha(state)
            new=op.sparse(target,labels)
            allowed=torch.zeros_like(target,dtype=torch.bool)
            allowed.flatten()[ix]=True
            if not len(ix):
                assert new is target and state['dynamic_alpha'] is pred
                if front:assert op.anchor(weight) is weight
            elif front:
                assert new is target
                if k=='F1':
                    g0=grad(hy.full_dynamic_opacity_mse(pred,md),pred)
                    g1=grad(hy.full_dynamic_opacity_mse(state['dynamic_alpha'],md),pred)
                    assert (g0[allowed]>0).all() and not g1[allowed].any()
                    assert op.anchor(weight) is weight
                else:
                    assert k=='F2' and state['dynamic_alpha'] is pred
                    den=weight.sum().clamp_min(1)
                    g0=grad((pred*weight).sum()/den,pred)
                    g1=grad((pred*op.anchor(weight)).sum()/den,pred)
                    assert (g0[allowed]>0).all() and not g1[allowed].any()
                assert torch.equal(g0[~allowed],g1[~allowed])
            else:
                assert k in ARMS[2:] and state['dynamic_alpha'] is pred
                assert torch.equal(new!=target,allowed) and md[allowed].all()
                assert (cam.valid_pixels[allowed]).all() and not (labels[allowed]==0).any()
                assert (new[allowed]>0).sum().item()==op.h['filled']
                g1=grad(pl.sparse_inverse_depth_loss(pred,new),pred)
                assert torch.equal(old_g[~allowed],g1[~allowed])
                assert torch.isfinite(g1).all() and not g1[allowed&(new==0)].any()
                assert g1[allowed&(new>0)].abs().min().item()>0 if (allowed&(new>0)).any() else True
            record=table.setdefault(k,Counter())
            record.update({key:int(op.h.get(key,0)) for key in ('n','masked','filled','a3','a17')})
            record.update(dict(views=1,changed=int(len(ix)>0)))
            assert torch.equal(target,orig)
    assert [table[k]['n'] for k in table]==[0,7844,2809,1749,347956,347956]
    print('ALL VIEWS',table)
    return table
def replay(data):
    # Run native paired losses with synthetic nondegenerate model outputs, real maps.
    # CPU adaptation substitutes the device only. No optimizer or renderer.
    tests=[]
    for c in CAM:
        key=max((v for v in data if v[1]==c),key=lambda v:len(data[v]['pix']))
        cam,conf=view(*key)
        def leaf(n=1,value=.47):return torch.full((n,320,480),value,requires_grad=True)
        p={x:leaf(3) for x in ('render','render_s','render_d')}
        p.update(alpha=leaf(),static_alpha=leaf(),dynamic_alpha=leaf(),depth=leaf(1,.062),static_depth=leaf(1,.081),
                 feature=leaf(6,.21),static_feature=leaf(4,.13))
        static=Bag(_xyz=torch.empty(0,3),get_xyz=torch.empty(0,3),_scaling=torch.empty(0,3))
        cam.full_proj_transform=cam.world_view_transform=torch.eye(4)
        cam.image_height=320;cam.image_width=480
        previous=None
        for arm in ['baseline','A',*(['F1','F2'] if c==CAM[0] else ['S1','S2','S3'])]:
            g=Overlay('A' if arm=='baseline' else arm,data);g.start(cam,100,'cpu')
            pair,geo=variants(tr,g,cpu=True,enabled=arm!='baseline')
            loss,rgb,out,info=pair(cam,p,args,100)
            sl,stats=geo(cam,p,static,args,Bag(scale=SCALE),Bag(plane_model=[0,0,1,0]),Bag(row=lambda _:conf))
            value=loss+sl
            grads=tuple(torch.autograd.grad(value,tuple(p.values()),allow_unused=True))
            assert torch.isfinite(value) and all(v is None or torch.isfinite(v).all() for v in grads)
            if previous is None:
                previous=(value.detach(),rgb.detach(),grads,sl.detach(),{k:v.detach() for k,v in out.raw.items()})
            else:
                x,y,prior,sl0,terms=previous
                assert torch.equal(y,rgb)
                if arm=='A':
                    assert torch.equal(x,value) and all(u is v or torch.equal(u,v) for u,v in zip(grads,prior))
                if arm!='F2':assert torch.equal(sl0,sl)
                permitted={'F1':'dynamic_opacity','S1':'depth','S2':'depth','S3':'depth'}.get(arm)
                assert all(k==permitted or torch.equal(v,terms[k]) for k,v in out.raw.items())
                assert all(torch.equal(u,v) for u,v in zip(grads[:3],prior[:3]))
            tests.append(dict(cam=c,raw=key[0],arm=arm,changed=len(g.ix),loss=float(value),rgb=float(rgb),geo=float(sl)))
    return tests
if __name__=='__main__':
    data=load()
    print('inputs loaded',len(data))
    cases=replay(data)
    table=whole(data)
    assert not torch.cuda.is_initialized()
    v=dict(status='PASS',count=len(data),checkpoint_meta=sha(d.Z/'formal_SH/complete_005000.pt.json'),
      scale=SCALE,targets=table,cases=cases,description='480 actual observations checked across disabled and five settings. Paired loss/gradient CPU replay uses synthetic renderer tensors and real supervision. No CUDA, training or model updates.',
      sources={p:sha(B/p) for p in ['validate.py','supervision.py','front/make.py','side/prepare.py']},
      memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    d.save(B/'cpu.json',v)
    print('PASS',sha(B/'cpu.json'))
