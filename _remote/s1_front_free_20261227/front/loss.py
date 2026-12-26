"""One routed legacy-front penalty, independent of the D right-camera path.

Use the already-built static state exactly as rendered for the RGB objective.
The extra raster calls use independent screen tensors and detached feature
labels. There is no extra RGB, depth, vehicle, pose or surface-coverage loss.
"""
from pathlib import Path
import importlib.util,hashlib,json,io
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
TARGET=W/HERE.parent.name/'front/train.npy'
PIN='f64287452381857f5b3d544192eda023b19c3e204b8bf78625e7522d39c247be'
STATIC=W/'s1_surface_20261226/D/runtime/code/surface_loss.py'
HISTOGRAM_SHA='93eb7f3a93313d1b6c340b4690d8cdefc5fa9ce81a67bc4ffced06256df23e6a'
def verified(p,digest):
    b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=digest:raise ValueError(p)
    return b
# Import separate stateless helpers without changing the frozen D module.
verified(STATIC,HISTOGRAM_SHA)
spec=importlib.util.spec_from_file_location('_front_histogram',STATIC)
kernel=importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernel)
metadata=json.loads(verified(HERE/'targets.json',PIN))
assert metadata['camera']=='CAM_FRONT' and metadata['label']==4 and metadata['held_times']==0
table=np.load(io.BytesIO(verified(TARGET,metadata['target_sha'])),allow_pickle=False)
assert table.dtype==np.float32 and table.shape==(metadata['totals']['retained'],4)
assert np.isfinite(table).all() and (table[:,0:2]==table[:,0:2].astype(int)).all()
assert np.all(np.diff(table[:,0].astype('i8')*153600+table[:,1])>0)
assert ((table[:,1]>=0)&(table[:,1]<153600)).all()
assert (table[:,2]-table[:,3]>.15+.025*table[:,2]).all() and (table[:,3]>0).all()
assert ((table[:,0]>=0)&(table[:,0]<199)&(table[:,0]%5!=4)).all()
DATA={int(i):np.ascontiguousarray(table[table[:,0]==i,1:]) for i in np.unique(table[:,0])}
assert len(DATA)==metadata['totals']['active']
assert all(len(DATA.get(int(k),()))==r['retained'] for k,r in metadata['rows'].items())
_AUDITED=False

def targets(cam,scale,device):
    raw=int(cam.raw)
    if raw not in DATA:return None
    if not getattr(cam,'legacy_front',False) or (cam.image_width,cam.image_height)!=(480,320):
        raise ValueError('Targets require original S1 front training coordinates')
    if abs(float(scale)-metadata['scale'])>1.e-8:raise ValueError('Unexpected normalized depth units')
    ix,z,obs=DATA[raw].T
    pix=ix.astype('i8')
    assert np.all(np.asarray(cam.joint_data['accepted_labels']).ravel()[pix]==4)
    # Cam.pts_depth belongs to the immutable native CPU observations.
    actual=cam.pts_depth.detach().reshape(-1).index_select(0,torch.from_numpy(pix).to(cam.pts_depth.device))
    if (actual/scale-torch.from_numpy(obs).to(actual.device)).abs().max().item()>1e-4:
        raise ValueError('Native depth mismatch at frame %d'%raw)
    return torch.from_numpy(pix).to(device),torch.from_numpy(z.copy()).to(device)

def objective(p,cam,b,ix,z,raster):
    state=p['_front_surface_state'] if '_front_surface_state' in p else p['_surface_state']
    edges,_,early=kernel.windows(z)
    hist=kernel.histogram(state,cam,b,ix,edges,raster)
    alpha=p['static_alpha'].detach().reshape(-1).index_select(0,ix)
    error=(hist.detach().sum(0)-alpha).abs().max()
    free=(hist*early).sum(0)
    # D is already at 5000 updates. E's 1000-step ramp has finished.
    term=.05*free.square().mean()
    if not (torch.isfinite(term)&(error<=5.e-5)):
        raise FloatingPointError(('legacy front static partition',float(error)))
    assert term.requires_grad
    return term,free.detach(),error

def audit(term,p,b,stats):
    global _AUDITED
    if _AUDITED or term.detach().item()<=0:return
    # Retain the training graph. None of the production .grad buffers is set.
    opacity=b.static._opacity
    unrelated=[v for v in (b.dynamic._opacity,b.static._features_dc,p['viewspace_points']) if v.requires_grad]
    g,*other=torch.autograd.grad(term,[opacity,*unrelated],allow_unused=True,retain_graph=True)
    assert g is not None and all(v is None for v in other)
    norm=float(g.detach().norm())
    if not np.isfinite(norm):raise FloatingPointError('invalid front opacity gradient')
    if norm>0:
        stats.update(front_free_opacity_grad_l2=norm,front_disconnected_inputs=len(unrelated))
        _AUDITED=True

def add_front(p,cam,routed,stats,b):
    if cam.camera_name!='CAM_FRONT':return routed
    if not (0<=cam.raw<199 and cam.raw%5!=4 and b.step>5000):
        raise ValueError('Expected a post-5K training observation')
    stats.update(front_target=0,front_free_loss=0.,front_free_mass=0.,front_partition_error=0.)
    if cam.raw not in DATA:return routed
    ix,z=targets(cam,b.scale,p['static_alpha'].device)
    from pair_render import raster
    term,free,error=objective(p,cam,b,ix,z,raster)
    stats.update(front_target=len(ix),front_free_loss=float(term.detach()),
                 front_free_mass=float(free.mean()),front_partition_error=float(error),
                 front_free_ge50=int((free>=.5).sum()))
    audit(term,p,b,stats)
    return routed+term
