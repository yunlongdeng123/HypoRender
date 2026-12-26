"""Independent CPU integration, calibration and gradient checks. No CUDA execution."""
from pathlib import Path
import hashlib,io,json,sys
import numpy as np
import torch
from types import SimpleNamespace
import surface_loss as s
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]
A=BASE/'s1_directed_split_20261226'
B=BASE/'s1_visibility_loss_20261225'
V=Path('/root/autodl-tmp/_wsjob/s1_median_seam_20261226/road/runtime')
RASTER=Path('/root/autodl-tmp/drivingeditor_repro/deps/diff-gaussian-rasterization')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h):
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h,p
    return b

def verify_channels():
    import diff_gaussian_rasterization as diff
    files=[Path(diff.__file__),Path(diff._C.__file__),V/'base_code/pair_render.py',V/'code/rendering.py',
        RASTER/'rasterize_points.cu',*(RASTER/'cuda_rasterizer'/n for n in ('backward.cu','config.h','forward.cu'))]
    src=[a.read_text() if a.suffix!='.so' else '' for a in files]
    checks=[(0,'grad_features,'),(0,'grad_opacities,'),(2,'GaussianRasterizer(raster_settings=settings(cam,args,degree))(**state)'),
        (3,"state['features']=torch.cat((f,z.square()),1)"),(4,'dL_dfeatures = torch::zeros({P, S}'),
        (5,'(feature - accum_rec_f[ch]) * dL_dchannel_f'),(5,'dL_dfeature[global_id * S + ch]'),(6,'#define MAX_FEATURES 24'),
        (7,'F[ch] += features[collected_id[j] * S + ch] * weight')]
    for k,match in checks:assert match in src[k],match
    return {str(p):sha(p) for p in files}

def cpu_gradient():
    # Five depth layers. A deliberately equal expected-depth pair straddles z=10 m.
    depth=torch.tensor([6.,8.,10.,12.,14.],dtype=torch.float32)
    scale=.02
    f=torch.zeros((5,23));f[:,-2]=depth*scale;f[:,-1]=1.
    cam=SimpleNamespace(raw=80,camera_name=s.CAM,image_width=1,image_height=1,
                        _road_static_depth=(80,torch.tensor([0]),torch.tensor([10.])))
    bundle=SimpleNamespace(scale=scale,static=SimpleNamespace(active_sh_degree=3),args={},step=1000)
    def mass(opacity):
        return opacity*(torch.cat([opacity.new_ones(1),1.-opacity[:-1]])).cumprod(0)
    def raster(view,args,degree,state,retain=True):
        assert retain==False and degree==3 and state['features'].shape==(5,24)
        assert view is cam and 'means2D' not in state
        result=mass(state['opacities'])@state['features'].double()
        return None,result[:,None,None],None,None
    original=sys.modules.get('pair_render')
    sys.modules['pair_render']=SimpleNamespace(raster=raster)
    def apply(a,arm='D'):
        state=dict(means3D=torch.zeros(5,3),features=f,opacities=a,mask=torch.ones(5,dtype=torch.bool))
        pkg=dict(static_alpha=mass(a).sum().reshape(1,1,1),_surface_state=state)
        stats=dict(median_target=1)
        fixed=torch.tensor(.25,dtype=torch.double,requires_grad=True)
        loss=s.add_surface(pkg,cam,fixed,stats,bundle,arm=arm,shift=None)
        assert state['features'] is f and state['opacities'] is a and len(state)==4
        assert a.grad is None and fixed.grad is None
        return loss-fixed,stats
    def run(values,arm='D'):
        a=torch.tensor(values,dtype=torch.double,requires_grad=True)
        l,stat=apply(a,arm)
        grad,=torch.autograd.grad(l,a)
        return dict(value=l.item(),grad=grad.tolist(),stats=stat,
            alpha=float(mass(a).detach().sum()),depth=float((mass(a)@depth.double()/mass(a).sum().clamp_min(.1)).detach()))
    d=run([.1,.1,.4,.15,.1])
    e=run([.1,.1,.4,.15,.1],'E')
    assert d['grad'][2]<0 and d['grad'][0]>0 and d['grad'][3]==0
    assert e['grad'][0]>d['grad'][0] and e['grad'][2]==d['grad'][2] and e['grad'][4]==0
    assert d['stats']['surface_opacity_grad_l2']>0 and e['stats']['surface_opacity_grad_l2']>0
    assert e['stats']['surface_free_opacity_grad_l2']>0
    assert d['stats']['surface_free_loss']==0 and abs(e['value']-d['value']-e['stats']['surface_free_loss'])<1e-12
    true=run([0.,0.,.8,0.,0.]);false=run([0.,.4,0.,2./3.,0.])
    assert true['value']==0 and abs(false['value']-.05)<1e-10
    assert abs(true['alpha']-false['alpha'])<1e-10 and abs(true['depth']-false['depth'])<1.e-8
    empty=run([0.]*5)
    assert empty['grad'][2]<0 and empty['grad'][1]==empty['grad'][3]==0
    a=torch.tensor([.1,.1,.4,.15,.1],dtype=torch.double,requires_grad=True)
    assert torch.autograd.gradcheck(lambda x:apply(x,'D')[0],a)
    assert torch.autograd.gradcheck(lambda x:apply(x,'E')[0],a)
    fixed=torch.tensor(.1,requires_grad=True)
    for c in ['CAM_FRONT','CAM_FRONT_LEFT']:
        stat={}
        assert s.add_surface({},SimpleNamespace(camera_name=c),fixed,stat,bundle,'D') is fixed and not stat
    assert s.add_surface({},cam,fixed,{'median_target':0},bundle,'E') is fixed
    if original is None:del sys.modules['pair_render']
    else:sys.modules['pair_render']=original
    return dict(D=d,E=e,correct=true,false_mixture=false,empty=empty,gradcheck=True,main_inputs_unchanged=True,non_target_unchanged=True)

def summary(a):
    return dict(n=int(len(a)),mean=float(np.mean(a)),min=float(np.min(a)),max=float(np.max(a)),p50=float(np.median(a)),p95=float(np.percentile(a,95)))

def calibration():
    src=A/'records/targets.json'
    spec=json.loads(read(src,'4f03c1c7a46de0f10c5ff48c0edac7b58691a7c627f6bade5a8d20f61a7ce1e9'))
    rays=json.loads(read(B/'records/rays.json','b5d724f892a3abf6deb22d19313f142e2185a8224c4c8e16a540f9754302b531'))
    assert spec['camera']==s.CAM and rays['actors'][2]==4 and spec['train_only'] and rays['train_only']
    assert {v['raw'] for v in spec['rows'].values()}=={t for t in range(199) if t%5!=4}
    totals=[];rows=[];confusion=np.zeros((3,3),dtype=np.int64)
    for key,v in sorted(spec['rows'].items()):
        if not v['n']:continue
        a=np.load(io.BytesIO(read(Path(spec['folder'])/key,v['sha'])),allow_pickle=False)
        idx,z=torch.from_numpy(a).T
        assert z.shape==(v['n'],)
        edges,bands,free=s.windows(z)
        edges_pad=torch.cat((torch.tensor([-torch.inf]),edges,torch.tensor([torch.inf])))
        first=bands.int().argmax(0)
        last=len(edges)-bands.flip(0).int().argmax(0)
        left=edges_pad[first];right=edges_pad[last+1]
        tau=s.tolerance(z)
        direct=np.load(io.BytesIO(read(Path(rays['folder'])/key,rays['rows'][key]['sha'])),allow_pickle=False)
        direct=direct[direct[:,1]==2];_,uv,j=np.intersect1d(idx.numpy(),direct[:,0],assume_unique=True,return_indices=True)
        actual=torch.from_numpy(direct[j,2])
        ids=torch.bucketize(actual,edges,right=True)
        near=bands[ids,uv];early=free[ids,uv]
        gt_near=(actual-z[uv]).abs()<=tau[uv]
        gt_early=actual<z[uv]-tau[uv]
        assert not (near&~gt_near).any() and not (early&~gt_early).any()
        exact=gt_early.long()+2*gt_near.long();predicted=early.long()+2*near.long()
        confusion+=np.bincount((3*exact+predicted).numpy(),minlength=9).reshape(3,3)
        assert ((left>=z-tau)&(right<=z+tau)&(left<=z)&(right>z)).all()
        assert torch.equal(first+bands.sum(0),last+1)
        assert torch.equal(free.sum(0),first-1) or ((free.sum(0)-first).abs()<=1).all()
        span=(right-left)/(2*tau)
        near_margin=torch.minimum(z-left,right-z)/tau
        trim=torch.maximum(left-(z-tau),(z+tau)-right)
        ids=torch.bucketize(z.contiguous(),edges,right=True)
        center_error=torch.abs(.5*(edges_pad[ids]+edges_pad[ids+1])-z)
        free_margin=z-tau-edges_pad[free.sum(0)]
        stats=torch.stack([span,near_margin,trim,trim/tau,center_error,center_error/tau,free_margin,free_margin/tau])
        assert torch.isfinite(stats).all()
        rows.append(dict(raw=v['raw'],n=len(z),depth_m=[float(z.min()),float(z.max())],window_fraction=float(span.mean()),
                         max_edge_loss_m=float(trim.max()),max_center_error_m=float(center_error.max()),
                         overlap=len(uv),true_close=int(gt_near.sum()),counted_close=int(near.sum())))
        totals.append(stats.numpy())
    assert len(rows)==108
    x=np.concatenate(totals,axis=1)
    assert x.shape[1]==1198796 and confusion.sum()==215201
    names=['retained_tolerance_fraction','symmetric_margin_in_tolerances','max_trim_m_per_ray','max_trim_in_tolerances',
           'target_to_bin_center_m','target_to_bin_center_in_tolerances','free_trim_m','free_trim_in_tolerances']
    assert x[0].min()>0 and x[3].max()<1. and x[5].max()<.5
    return dict(raws=rows,stats={n:summary(d) for n,d in zip(names,x)},matrix=confusion.tolist(),
               definition='Rows exact, columns via bins, classes [behind or abstain, in front, within tolerance]. Source rays only for checking.',
               measured_near_retention=float(confusion[2,2]/confusion[2].sum()),
               measured_front_retention=float(confusion[1,1]/confusion[1].sum()))
if __name__=='__main__':
    assert __debug__ and not torch.cuda.is_available()
    obj=dict(module=sha(ROOT/'surface_loss.py'),test=sha(Path(__file__)),cuda_executed=False,inputs=verify_channels(),
             gradients=cpu_gradient(),coverage=calibration())
    dest=ROOT/'check.json'
    dest.write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')
    print('verified',len(obj['coverage']['raws']),sha(dest),obj['coverage']['matrix'],obj['coverage']['measured_near_retention'])
    for name,metrics in obj['coverage']['stats'].items():print(name,metrics['min'],metrics['mean'],metrics['max'])

