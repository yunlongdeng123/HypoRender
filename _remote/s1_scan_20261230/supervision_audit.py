"""Actual scalar and tensor adjoints for the frozen I10 / S10 loss path.
CUDA_VISIBLE_DEVICES='' taskset -c 3 /root/autodl-tmp/envs/drivingeditor/bin/python -IB supervision_audit.py --verify
"""
import os,sys,math,json,hashlib,ast,resource,shutil,gzip
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
if not __debug__:raise RuntimeError('Requires assertions')
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
if os.nice(0)<19:os.nice(19-os.nice(0))
HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
OLD=HERE.parent/'s1_identity_20261230'
S=W/HERE.name
I=W/OLD.name
R=I/'runtime'
H=HERE.parent/'s1_d_hires_20261227'
E=HERE.parent/'s1_vehicle_timing_20261229/early'
TARGET=HERE/'supervision_audit.json'
assert min(shutil.disk_usage(x).free for x in ('/',I,S))>10_000_000_000
sys.path.insert(0,str(HERE))
import child597 as ch
sys.path[:0]=list(map(str,[R/'base_code',R/'engine',R/'code',H,E]))
import numpy as np,cv2,torch
from torch import nn
import torch.nn.functional as F
from omegaconf import OmegaConf
torch.set_num_threads(1);torch.set_num_interop_threads(1)
cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
import pair_losses as pl,dual,early_rgb as early,road_masks,median_depth,surface_loss
from utils import paper_losses as paper,hybrid30k_losses as hybrid
assert Path(pl.__file__)==R/'base_code/pair_losses.py' and Path(dual.__file__)==H/'dual.py'
assert Path(ch.__file__)==HERE/'child597.py' and not torch.cuda.is_initialized()
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def fl(x):return float('%.9g'%float(x))
cfg=OmegaConf.load(R/'config_C.json')
scale=float(np.linalg.norm(np.loadtxt(R/'inputs/transform_matrix.txt')[:3,0]))
def bindings():
    paths=['config_C.json','views.json','inputs/transform_matrix.txt','base_code/pair_losses.py','base_code/train_pair.py',
        'base_code/ablation_models.py','base_code/front3_data.py','base_code/confidence.py','base_code/pair_render.py',
        'engine/scene/envlight.py','engine/scene/waymo_loader2.py','engine/utils/camera_utils.py','engine/scene/cameras.py',
        'engine/utils/loss_utils.py','engine/utils/hybrid30k_losses.py','engine/utils/paper_losses.py',
        'code/train.py','code/road_masks.py','code/median_depth.py','code/route.py','code/road_support.py','code/surface_loss.py']
    bound=[read(p/'bound.json')['files'] for p in (I,S)]
    pins={}
    for rel in paths+['code/rendering.py','base_code/editable_models.py']:
        checks=[]
        for job,d in zip((I,S),bound):
            p=job/'runtime'/rel;h=sha(p)
            assert d[str(p.resolve())]==h,p
            checks.append(h)
        if rel in paths:assert len(set(checks))==1,rel
        pins[rel]=checks[0] if len(set(checks))==1 else dict(zip(['I10','S10'],checks))
    for path in (OLD/'child597.py',HERE/'child597.py',H/'dual.py',H/'native_rgb.py',E/'early_rgb.py',
                 HERE.parent/'s1_vehicle_full_20261230/all_rgb.py'):
        h=sha(path);assert bound[1][str(path)]==h
        if path.parent!=HERE:assert bound[0][str(path)]==h
        pins[str(path.relative_to(HERE.parent))]=h
    def pick(path,name):
        tree=ast.parse(path.read_text())
        node,=[k for k in ast.walk(tree) if isinstance(k,ast.FunctionDef) and k.name==name]
        return ast.dump(node)
    for n in ('render','_pass','_shade'):
        assert pick(R/'code/rendering.py',n)==pick(S/'runtime/code/rendering.py',n)
    assert pick(OLD/'child597.py','valid_front')==pick(HERE/'child597.py','valid_front')
    assert early.FIRST['B6']==500
    for job in (I,S):
        early.TRAIN=job/'runtime/code/train.py'
        space={}
        exec(early.compile_fresh(),space)
        names=set(space['main'].__code__.co_names)
        assert {'routing_backward','dual','backward','losses','route','optimizer','step'}<=names
    required={'base_code/train_pair.py':['from scene.envlight import EnvLight','env=EnvLight(args.env_map_res).cuda()'],
     'engine/scene/envlight.py':['self.base = torch.nn.Parameter','0.5 * torch.ones','lr=training_args.envmap_lr','boundary_mode='],
     'code/train.py':['env.optimizer.step()','routing_backward(loss,non_rgb+routed,env_loss,b,p)','loss+=extra;non_rgb+=extra'],
     'code/rendering.py':['render=rgb+(1-a)*env','render_s=rs+(1-aa)*env'],
     'base_code/front3_data.py':['valid &= labels!=255','optical_z=np.where(static_ok','semantic == 10','sky_mask*torch.from_numpy(v==0)'],
     'base_code/pair_losses.py':['pkg[\'feature\'][5:]','depth=sparse_inverse_depth_loss','sky=sky_loss','dynamic_alpha\']=state[\'dynamic_alpha\']*valid'],
     'code/route.py':["ARM='D'",'add_median_depth','add_surface']}
    lines={}
    for file,tokens in required.items():
        s=(R/file).read_text().splitlines()
        for token in tokens:
            hits=[n+1 for n,x in enumerate(s) if token in x]
            assert hits,(file,token)
            lines.setdefault(file,{})[token]=hits
    return dict(bound={x.name:sha(x/'bound.json') for x in (I,S)},code=pins,lines=lines,script=sha(Path(__file__)))
def function(path,name,scope,sizes=False):
    # Keep the original math. Only change CUDA allocation sites and optional shape assertions.
    node,=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name]
    for v in ast.walk(node):
        if isinstance(v,ast.Attribute) and v.attr=='cuda':v.attr='cpu'
        if isinstance(v,ast.Constant) and v.value=='cuda':v.value='cpu'
        if sizes and isinstance(v,ast.Constant) and v.value in (320,480,640,960):
            v.value={320:17,480:17,640:34,960:34}[v.value]
    ns=dict(scope)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    return ns[name]
labels_cpu=function(R/'base_code/pair_losses.py','labels_of',vars(pl))
base=function(R/'base_code/pair_losses.py','base_loss',dict(vars(pl),labels_of=labels_cpu))
routed_low=function(R/'base_code/ablation_models.py','confidence_routed_rgb',vars(pl))
back_low=function(R/'code/train.py','routing_backward',globals())
static_geo=function(R/'base_code/ablation_models.py','static_geometry_loss',dict(vars(pl),
                 project=lambda x,c:(torch.zeros((0,2),dtype=torch.long),None,torch.zeros(0,dtype=torch.bool))))
grid=early.Grid('B6',dual)
ch.valid_front(dual)
# ch.valid_front is a one-line source transformation. Reuse its actual code object.
def high_loss(target,lens):
    import types
    fn=dual.losses
    size={320:17,480:17,640:34,960:34}
    def resize(v):return tuple(map(resize,v)) if isinstance(v,tuple) else size.get(v,v) if type(v)==int else v
    code=fn.__code__.replace(co_consts=tuple(map(resize,fn.__code__.co_consts)))
    return types.FunctionType(code,dict(fn.__globals__,get_rgb=lambda i,c:target,optical=lambda name:lens))
def low_image(cam,layer):
    s=cam.sky_mask
    count=3
    x=torch.ones_like(s,dtype=torch.float32);zero=x*0
    o=layer.a*x;d=layer.d*x
    feat=torch.cat((x*2,zero,zero,zero,o*(1-d),d),0)
    alpha=feat[4:].sum(0,keepdim=True)
    return dict(alpha=alpha,dynamic_alpha=d,static_alpha=o,depth=alpha*layer.z,
        static_depth=o*layer.z,feature=feat,static_feature=torch.cat((o*2,zero,zero,zero),0))
def probe(case,high):
    # One premultiplied static and one foreground layer with a shared environment sample.
    # Screen inputs stand in for differentiable raster positions. No CUDA kernels.
    par=lambda x:nn.Parameter(torch.tensor(float(x)))
    valid=case not in ('ignore','road','invalid')
    label=2 if case=='vehicle' else (0 if valid else 255)
    sky=case in ('sky','sky_edge','clear_sky')
    name=CAMS[0] if case not in ('road','invalid','side_sky') else CAMS[1]
    if case=='side_sky':sky=True
    n=17
    fill=lambda b:torch.full((1,n,n),bool(b))
    sky_mask=fill(sky)
    if case=='sky_edge':
        sky_mask[:]=False;sky_mask[:,8,8]=True
    mask=fill(valid)
    target=torch.full((3,n,n),.8)
    cam=NS(raw=73,camera_name=name,legacy_front=name==CAMS[0],image_width=n,image_height=n,original_image=target,
           objects=torch.full((n,n),label,dtype=torch.long),valid_pixels=mask,observed_dynamic_mask=fill(label==2).float(),
           sky_mask=sky_mask,pts_depth=torch.zeros(1,n,n))
    maps=NS(row=lambda c:dict(owner=torch.ones(n,n)))
    road=fill(case=='road')[0];cam._road_color_only=(road,int(road.sum()),cam.raw,name)
    env=nn.Module();env.base=par(.5)
    static=NS(_xyz=nn.Parameter(torch.zeros((1,3))),_scaling=par(0),_rotation=par(0),_features_rest=par(0),
              _features_dc=par(.7),_opacity=par(.25))
    static.get_xyz=static._xyz
    dynamic=par(.3)
    # Uniform color and opacity stand in for each valid raster contribution.
    present=case not in ('empty','clear_sky')
    l=NS(a=static._opacity*float(present),d=par(.15)*float(present),z=par(15*scale))
    b=NS(env=env,static=static,handoff=None,step=500 if high else 499,arm='R')
    def make(width):
        screen=torch.zeros((2,3),requires_grad=True)
        s,d=static._features_dc+screen[0,0],dynamic+screen[1,0]
        a=l.a;v=l.d;ctx=env.base
        mix=(v*d+(1-v)*a*s)+(1-(v+(1-v)*a))*ctx
        def img(y):return y.expand(3,width,width)
        return dict(render=img(mix),render_s=img(a*s+(1-a)*ctx),render_d=img(v*d+(1-v)*ctx),viewspace_points=screen)
    lo=make(n);lo.update(low_image(cam,l))
    _,raw,result,info=base(cam,lo,cfg,b.step)
    if high:
        hi=make(2*n)
        raw,routed,sky_loss,_=high_loss(dual.up(target),dual.up(fill(case!='invalid')[0]))(hi,cam,info,cfg,result,maps,{})
        pkg=hi
    else:
        routed,sky_loss,_=routed_low(lo,info,cfg,maps,cam)
        if name!=CAMS[0]:
            term=function(R/'code/road_masks.py','static_road_term',globals(),True)
            routed=routed+term(lo,cam,road)
        pkg=lo
    # Expose exactly which RGB buffers enter the statics' and environment's losses.
    def d(y,x):
        z,=torch.autograd.grad(y,x,retain_graph=True,allow_unused=True)
        return 0. if z is None else fl(z.sum().detach())
    rec=dict(mixed=d(routed,pkg['render']),static=d(routed,pkg['render_s']),env_mixed=d(sky_loss,pkg['render']),
             env_static=d(sky_loss,pkg['render_s']),env_before_override=d(raw,env.base),full_dynamic=d(raw,dynamic))
    # Exclude every regularizer in this isolated RGB probe. Attach zero to the low screen
    # so the production dual-grid routine can observe both screen slots.
    zz=lo['viewspace_points'].sum()*0
    if high:
        grid.pending=None
        grid.backward(raw+zz,routed+zz,sky_loss,b,lo,hi,{})
    else:back_low(raw,routed,sky_loss,b,lo)
    for k,p in [('static_color',static._features_dc),('opacity',static._opacity),('env',env.base),('dynamic_color',dynamic)]:
        assert p.grad is not None and torch.isfinite(p.grad)
        rec[k]=fl(p.grad)
    assert abs(rec['dynamic_color']-rec['full_dynamic'])<1.e-6
    if case in ('sky','side_sky','clear_sky'):assert rec['env']<0
    else:assert rec['env']==0
    if case in ('ignore','road','invalid','vehicle','empty','clear_sky'):assert rec['mixed']==0 or not present
    if case in ('ignore','invalid','vehicle','empty','clear_sky'):assert rec['static_color']==rec['opacity']==0
    if case in ('sky','side_sky','sky_edge','background','road'):assert rec['static_color']<0 and rec['opacity']<0
    if case in ('empty','background','vehicle'):assert rec['env_before_override']<0
    if case=='road':assert rec['static']<0 and rec['dynamic_color']==0
    if case=='vehicle':assert rec['dynamic_color']<0
    return rec
def depth_tests():
    out={}
    def parameter(x):return nn.Parameter(torch.tensor(float(x)))
    for mode in ['background','ignore','vehicle','sky']:
        s=17
        v=mode!='ignore'
        md=mode=='vehicle'
        label=2 if md else (0 if v else 255)
        shape=(1,s,s)
        x=NS(a=parameter(.25),d=parameter(0.),z=parameter(.4))
        target=torch.full((3,s,s),.8)
        cam=NS(original_image=target,objects=torch.full(shape,label),image_height=s,image_width=s,
               observed_dynamic_mask=torch.full(shape,float(md)),valid_pixels=torch.full(shape,v),
               sky_mask=torch.full(shape,mode=='sky'),pts_depth=torch.full(shape,.4 if mode in ('background','vehicle') else 0.))
        pkt=low_image(cam,x);pkt.update(render=target,render_s=target,render_d=target)
        _,_,loss,info=base(cam,pkt,cfg,10000)
        def g(key,par):
            d,=torch.autograd.grad(loss.weighted[key],par,retain_graph=True)
            return fl(d)
        row=dict(normalized_depth=fl(info['depth'][0,0,0].detach()),d_depth_da=g('depth',x.a),d_depth_dz=g('depth',x.z),
             d_sky_da=g('sky',x.a),d_union_d_dyn_alpha=g('dynamic_opacity',x.d),d_entropy_da=g('opacity_entropy',x.a))
        assert row['d_entropy_da']>0 and abs(row['normalized_depth']-1/(.25/.4+.75/900))<1.e-5
        if mode in ('background','vehicle'):assert row['d_depth_da']<0<row['d_depth_dz']
        else:assert row['d_depth_da']==row['d_depth_dz']==0
        assert (row['d_sky_da']>0)==(mode=='sky')
        assert (row['d_union_d_dyn_alpha']<0)==md
        out[mode]=row
    out['weights_at_10000']=loss.weights
    # Full geometry loss, no candidate kernels in the road-plane regularizer.
    # One measured pixel, depth exactly correct. The only pressure on alpha is the
    # support term when background and alpha < .7.
    sgcm=NS(plane_model=[0,0,1,0]);bank=NS(scale=scale)
    st=NS(_xyz=torch.empty(0,3),get_xyz=torch.empty(0,3),_scaling=torch.ones(1))
    for tag,lab,alpha,offset,has in [('covered',0,.8,0,True),('shortfall',0,.25,0,True),
          ('farther',0,.25,1,True),('ignore',255,.25,0,False),('vehicle',2,.25,0,True),('unmeasured',0,.25,0,False)]:
        a=parameter(alpha);z=parameter((20+offset)*scale)
        dep=torch.zeros(1,320,480)
        if has:dep[0,100,150]=20*scale
        camera=NS(objects=torch.full_like(dep,float(lab)),pts_depth=dep)
        pkt=dict(static_alpha=a.expand_as(dep),static_depth=(z*a).expand_as(dep))
        value,stats=static_geo(camera,pkt,st,cfg,bank,sgcm)
        da,dz=torch.autograd.grad(value,[a,z])
        out['static_'+tag]=dict(eligible=stats['depth_anchor_pixels'],d_alpha=fl(da),d_z=fl(dz))
        assert (float(da)<-1.e-4)==(tag in ('shortfall','farther'))
        assert (float(dz)>1.e-4)==(tag=='farther')
    for opacity in [.05,.25]:
        a=parameter(opacity);z=parameter(21.)
        v,use=median_depth.term(dict(static_alpha=a[None],static_depth=(a*z*scale)[None]),
               torch.tensor([0]),torch.tensor([20.]),scale,1000)
        delta,=torch.autograd.grad(v,z)
        assert bool(use.item())==(opacity>=.1)==(float(delta)>0)
        out['median_alpha_'+str(opacity)]=dict(used=bool(use.item()),d_z_m=fl(delta))
    h=parameter(.2)
    cover=surface_loss.loss_terms(h.expand(1,1),torch.ones(1,1),torch.zeros(1,1),1000)[0]
    dc,=torch.autograd.grad(cover,h)
    assert dc<0
    out['surface_mass_0.2_d_cover']=fl(dc)
    return out
def coverage():
    d=read(I/'bound.json')['files']
    fields={c:Counter() for c in CAMS}
    per={};examples={}
    hashset=hashlib.sha256()
    def count(x):return int(np.count_nonzero(x))
    def check(p,h):
        assert sha(p)==h,p
        hashset.update(bytes.fromhex(h))
    for v in read(R/'views.json'):
        i,c=v['raw'],v['camera'];k=CAMS.index(c)
        info=v['input_sha256'];check(v['quality'],info['quality'])
        with np.load(v['quality'],allow_pickle=False) as f:
            lab=f['train'];ok=f['static_ok'].astype(bool);road=f['road_ok'].astype(bool)
        valid=lab!=255;dyn=(lab>0)&valid;bg=lab==0
        assert not (ok&~bg).any() and not (road&valid).any()
        if not k:
            path=R/f'cache/camera_{i:03d}.npz';check(path,d[str(path)])
            sp=R/f'inputs/sky/sky_0/0065{i:03d}.png';check(sp,d[str(sp)])
            sm=cv2.imread(str(sp),-1)
            assert sm.shape==(1280,1920)
            sky=(cv2.resize((sm>0).astype('f'),(480,320))>0)&bg
            with np.load(path,allow_pickle=False) as f:
                assert np.array_equal(f['labels'],lab)
                dep=f['depth'].reshape(lab.shape)
            assert not road.any()
            lens=np.ones(lab.shape,bool)
        else:
            for field in ('instance','semantic','depth','valid'):check(v[field],info[field])
            assert np.array_equal(cv2.imread(v['instance'],-1),lab)
            lens=cv2.imread(v['valid'],-1)>0
            assert not (valid&~lens).any()
            sky=bg&(np.load(v['semantic'],allow_pickle=False)==10)
            with np.load(v['depth'],allow_pickle=False) as f:dep=f['depth']*scale
            mask,_=road_masks.fetch(i,c)
            assert np.array_equal(mask.numpy(),road)
        dep=np.where(ok|dyn,dep,0.)
        assert np.isfinite(dep).all() and not dep[~valid].any()
        def erode(x):return cv2.erode(x.astype('B'),np.ones((5,5),'B'),borderValue=1)>0
        geo=erode(bg)&(dep>.5*scale)&(dep<80*scale)
        env=erode(sky)
        zeros=(~valid)&lens
        rec=dict(views=1,grid=lab.size,optical=count(lens),background=count(bg),dynamic=count(dyn),
                 sky=count(sky),environment=count(env),non_sky_bg=count(bg&~sky),static_ok=count(ok),
                 ignore_in_lens=count(zeros),road_rgb_only=count(road),ignore_no_rgb=count(zeros&~road),
                 depth_measured=count(dep>0),depth_dynamic=count(dyn&(dep>0)),depth_static_anchor=count(geo),
                 background_without_depth=count(bg&(dep==0)),non_sky_bg_without_depth=count(bg&~sky&(dep==0)))
        if k==2:
            ix,_=median_depth.data(i)
            assert road.ravel()[ix.numpy()].all()
            rec['median_targets']=len(ix)
        if k:assert not (road&~lens).any()
        assert rec['background']+rec['dynamic']+rec['ignore_in_lens']==rec['optical']
        fields[c].update(rec);per[i,c]=rec
        if i in (59,73,79,97,154):examples[f'{i:03}_{c}']=rec
    assert len(per)==597
    expected=read(I/'data_verified.json')['views']
    assert expected==read(S/'data_verified.json')['views']
    assert fields[CAMS[0]]['depth_measured']==expected['native_measured']
    assert sum(fields[k]['depth_measured'] for k in CAMS[1:])==expected['side_measured']
    # Audit closed I10 observations; never read the in-flight S10 log.
    raw=Counter();logs={};events=Counter()
    for sub in ['R','5000','10000']:
        path=I/'fit1'/sub/'steps.jsonl'
        logs[sub]=sha(path)
        with path.open() as f:
            for line in f:
                item=json.loads(line)
                idx=item['raw'],item['camera_name']
                ss=item['stats'];r=per[idx]
                assert item['step']==sum(events[x] for x in ('low','high'))+1
                width=ss['rgb_width']
                assert width==(480 if item['step']<500 else 960)
                events['low' if width==480 else 'high']+=1
                assert ss['depth_anchor_pixels']==r['depth_static_anchor'],(idx,ss['depth_anchor_pixels'],r['depth_static_anchor'])
                if idx[1]!=CAMS[0]:assert ss['road_added_pixels']==r['road_rgb_only']
                if idx[1]==CAMS[2]:assert ss['median_target']==r['median_targets'] and ss['surface_arm']=='D'
                if width==960:
                    assert math.isfinite(ss['rgb_env'])
                    events['high_env_objective_nonzero']+=int(ss['rgb_env']!=0)
                raw[idx]+=1
    assert set(raw)==set(per) and sum(raw.values())==10000 and min(raw.values())==16 and max(raw.values())==17
    return dict(low_grid_per_camera=fields,examples=examples,inputs_hash=hashset.hexdigest(),I10_log_sha=logs,I10_log_counts=events)
def environment():
    # Read the frozen I10 state only. Consume inert storage descriptors, never torch.load.
    a=HERE.parent/'s1_robust_20261230'
    src=a/'trajectory.py'
    assert sha(src)=='4ba8ce54a6529a3d80d10e513dff60dfc4e663536ee64577acf5de42f0626383'
    sys.path.insert(0,str(a))
    import trajectory as tr
    assert Path(tr.__file__)==src
    ck=I/'fit1/10000/complete_010000.pt'
    pin=read(I/'handoff_verified.json')['checkpoint']
    assert pin==read(ck.with_suffix('.pt.json'))['sha256']==sha(ck)
    stores={};faces=[];second=[];step=None
    with gzip.open(ck,'rb') as f:
        def item():
            u=tr.Inert(f);u.stores=stores;return u.load()
        magic,version,head,state,order=[item() for _ in range(5)]
        assert magic==0x1950a86a20f9469cfc6c and version==1001 and head['little_endian']
        assert state['step']==10000==state['counters']['optimizer_updates'] and state['method']=='SH'
        assert state['source_sha256']['engine/scene/envlight.py']==sha(R/'engine/scene/envlight.py')
        base,opt=state['environment']
        adam,=opt['state'].values()
        group,=opt['param_groups']
        assert group['lr']==cfg.envmap_lr and group['eps']==1.e-15
        var=adam['exp_avg_sq']
        assert order.index(var.key)<order.index(base.key) and len(stores)==len(order)
        for ref in (base,var):
            assert ref.shape==(6,1024,1024,3) and ref.strides==(3145728,3072,3,1) and ref.offset==0
        for key in order:
            kind,n=stores[key]
            assert int.from_bytes(f.read(8),'little')==n
            if key==adam['step'].key:
                assert n==1
                step=int(np.frombuffer(f.read(np.dtype(kind).itemsize),kind)[0])
            elif key in (base.key,var.key):
                assert kind=='<f4' and n==6*1024**2*3
                for idx in range(6):
                    x=np.frombuffer(f.read(1024**2*3*4),kind).reshape(-1,3)
                    assert x.shape==(1024**2,3) and np.isfinite(x).all()
                    if key==var.key:
                        assert x.min()>=0
                        second.append((x>0).any(1))
                    else:
                        changed=(x!=.5).any(1)
                        touched=second[idx]
                        faces.append(dict(texels=len(x),unchanged=int((~changed).sum()),
                            nonzero_second=int(touched.sum()),changed_and_zero_second=int((changed&~touched).sum()),
                            unchanged_and_zero_second=int((~changed&~touched).sum()),
                            mean_abs_from_half=fl(np.abs(x-.5).mean(dtype=float))))
                if key==base.key and step is not None:break
            else:
                remaining=n*np.dtype(kind).itemsize
                while remaining:
                    block=min(1<<20,remaining)
                    assert len(f.read(block))==block
                    remaining-=block
    assert step==10000 and len(faces)==6 and any(d['nonzero_second'] for d in faces)
    totals={k:sum(d[k] for d in faces) for k in faces[0] if k!='mean_abs_from_half'}
    return dict(source=sha(src),checkpoint=pin,shape=list(base.shape),optimizer_steps=step,lr=group['lr'],
          faces=faces,totals=totals,unchanged_percent=fl(100*totals['unchanged']/totals['texels']))
def gray_cases():
    # Frozen gray support from the original report. Compare its physical pixels to the
    # actual native/rectified training grids. No new brightness thresholds.
    import native_rgb as rgb
    receipt=OLD/'static_coverage.json';src=OLD/'static_coverage.py'
    assert sha(receipt)=='ef0ebd7d60c733144d2517d25062515ea816a5b20fbd1504f8f49d4cd6481fdb'
    ref=read(receipt);pan=I/'score/panels/manifest.json'
    assert sha(pan)==ref['bindings']['panels'] and sha(src)==ref['bindings']['script']
    scope=dict(np=np,cv=cv2,read=read,e=NS(CAL=rgb.CAL,CAMS=CAMS,read=read))
    detect=function(src,'gray',scope)
    fy,fx=function(src,'maps',scope)()
    selected=read(pan)['rows']
    idx={(x['raw'],x['camera']):x for x in read(R/'views.json')}
    totals=Counter();results={}
    for q in selected:
        if q['kind']!='deletion':continue
        case=q['file'];i,c=q['raw'],q['camera']
        left,top,right,bottom=q['xyxy'];sl=np.s_[top:bottom,left:right]
        p=I/f'F10/{i:03}_{c}.png';assert sha(p)==q['hashes']['I10']
        im=cv2.imread(str(p),1)[sl][:,:,::-1]
        gt=np.rint(rgb.get_physical_rgb(i,c).numpy().transpose(1,2,0)[sl]*255).astype('B')
        gray=detect(im,gt)
        u,v=np.mgrid[top:bottom,left:right]//2
        a=idx[i,c]
        with np.load(a['quality'],allow_pickle=False) as z:
            train=z['train'];physical=z['physical'][u,v];ok=z['static_ok'].astype(bool);road=z['road_ok'].astype(bool)
        optical=rgb.get_physical_valid(c).numpy()[sl]
        if c==CAMS[0]:
            y,x=fy[sl],fx[sl]
            sky=cv2.resize((cv2.imread(str(R/f'inputs/sky/sky_0/0065{i:03d}.png'),-1)>0).astype('f'),(480,320))>0
            with np.load(R/f'cache/camera_{i:03d}.npz',allow_pickle=False) as z:dep=z['depth'].reshape(320,480)
        else:
            y,x=u,v
            sky=np.load(a['semantic'],allow_pickle=False)==10
            with np.load(a['depth'],allow_pickle=False) as z:dep=z['depth']*scale
        bg=train==0;sky&=bg
        erode=lambda a:cv2.erode(a.astype('B'),np.ones((5,5),'B'),borderValue=1)>0
        use=gray&optical&(y>=0)&(y<320)&(x>=0)&(x<480)&((physical==255)|(physical==0))
        y,x=y[use],x[use]
        def n(a):return int(a[y,x].sum())
        item=dict(off_vehicle=len(x),physical_ignore=int((physical[use]==255).sum()),train_bg=n(bg),
          train_road=n(road),train_sky=n(sky),train_env_rgb=n(erode(sky)),train_no_rgb=n((train==255)&~road),
          train_dynamic=n((train!=255)&~bg),train_static_depth=n(ok&(dep>0)),
          train_static_anchor=n(erode(bg)&ok&(dep>.5*scale)&(dep<80*scale)),
          equal_midgray=int(np.sum((im[use]==128).all(-1))))
        assert item['off_vehicle']==ref['panels'][case]['I10']['off_vehicle'],(case,item)
        assert len(x)==sum(item[k] for k in ['train_bg','train_road','train_no_rgb','train_dynamic'])
        totals.update(item);results[case]=item
    assert len(results)==16 and totals['off_vehicle']==ref['main16']['I10']['off_vehicle']
    return dict(reference=sha(receipt),rows=results,total=totals)
def audit():
    pins=bindings()
    tests=['background','sky','vehicle','side_sky','sky_edge','empty','clear_sky','ignore','invalid','road']
    rgb={str(width):{case:probe(case,width==960) for case in tests} for width in (480,960)}
    geometry=depth_tests()
    counts=coverage()
    examples=gray_cases()
    state=environment()
    assert not torch.cuda.is_initialized()
    return dict(schema='s1.supervision.cpu.v1',status='PASS',bindings=pins,torch=torch.__version__,
      flow='train label + RGB + sparse Z -> premultiplied RGB + transmittance * environment -> RGB routing and low-grid geometry -> parameter gradients',
      rgb=rgb,geometry=geometry,coverage=counts,I10_gray_samples=examples,I10_environment=state,
      methods=[
        'I10 and S10 bind the same RGB and geometry code. Their track clocks differ. Inspect S10 source only. Training log and environment state observations are from sealed I10.',
        'Actual base_loss, confidence_routed_rgb, dual.losses after valid_front, train.routing_backward and Grid.backward. CUDA allocation sites redirected to CPU. Loss shape checks changed from 480/960 widths to 17/34. Uniform unit confidence masks.',
        'RGB-only tests sum pixel adjoints for combined and static render, then read final gradients after routing. One scalar color per component. Synthetic foreground alpha .15 and color .3, static alpha .25 and color .7, shared environment sample .5, RGB target .8. Empty and clear_sky set both geometry contributions to zero. Sky_edge is a single pixel.',
        'Geometry tests isolate weighted terms at step 10000. Base depth and its derivative in normalized model units, synthetic measured depth .4. Static-only geometry at 20 m with a single measured pixel. No candidate plane kernels. Surface derivative refers to coverage mass, not a new Gaussian.',
        'Coverage counts per input pixel on 480x320 before grid upsampling. Spatial environment support is background sky eroded by radius 2. Road_rgb_only denotes the extra static RGB route. Right-side road depth and surface constraints use a subset. Ignore can still receive alpha entropy and smoothness.',
        'I10 gray samples use the previous 16 fixed physical identity crops before deletion. Each case counted separately. Front mapped via the original distortion lookup, sides via twofold scaling. Same-ray mask coverage does not measure contributions via other views, neighboring texels, occlusion or shared primitives.',
        'Environment state is measured over the entire cubemap. Unchanged means all RGB channels exactly .5. Nonzero second means at least one positive Adam exp_avg_sq. This is not a pixel count. No causal image-quality inference or GPU raster derivatives.'])
if __name__=='__main__':
    assert sys.argv[1:] in (['--write'],['--verify'])
    doc=audit()
    blob=(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    assert len(blob)<100000
    if sys.argv[1]=='--write' and not TARGET.exists():
        with TARGET.open('xb') as f:f.write(blob)
    assert TARGET.read_bytes()==blob
    print('PASS',len(blob),sha(TARGET),doc['I10_gray_samples']['total'],doc['I10_environment']['totals'],
          'peak_rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'free',shutil.disk_usage(S).free)

