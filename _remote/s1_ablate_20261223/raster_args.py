"""Record the arguments just upstream of the CUDA call. CPU, identical camera and scene inputs."""
from isolate import *
import ast,torch,numpy as np
from types import SimpleNamespace
from unittest.mock import patch

class Recorded:
    def __init__(self,raster_settings):self.settings=raster_settings
    def __call__(self,**kw):return None,self.settings,kw,None
class Config(dict):
    __getattr__=dict.__getitem__
def extract(p,names):
    src=ast.parse(p.read_text())
    fns=[f for f in src.body if isinstance(f,ast.FunctionDef) and f.name in names]
    assert len(fns)==len(names)
    env=dict(torch=torch,math=math,GaussianRasterizer=Recorded,GaussianRasterizationSettings=dict)
    exec(compile(ast.Module(body=fns,type_ignores=[]),str(p),'exec'),env)
    return env
def check():
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(77)
    root,r=setup('fov')
    cfg=Config(read(r/'config_C.json'))
    py=r/'base_code/pair_render.py'
    source=[py,U/'views065.py',U/'capture.py',r/'engine/utils/graphics_utils.py']
    pair=extract(py,['settings','raster'])
    # The legacy wrapper hard-codes the device only for its constant black background.
    def zeros(n,device):
        assert n==3 and device=='cuda'
        return torch.zeros(n)
    pair['torch']=SimpleNamespace(zeros=zeros,zeros_like=torch.zeros_like)
    actual=extract(source[1],['draw'])
    actual['raster']=extract(source[2],['raster'])['raster']
    projection=extract(source[3],['getProjectionMatrixCenterShift'])['getProjectionMatrixCenterShift']
    mock=SimpleNamespace(GaussianRasterizationSettings=dict,GaussianRasterizer=Recorded)
    def vals(d):return torch.rand(17,d)
    data=dict(means3D=vals(3),scales=vals(3),rotations=vals(4),opacities=vals(1),
              features=vals(21),colors_precomp=vals(3),mask=(vals(1)>.1).flatten())
    checks=0
    def compare(a,b):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for n,val in a.items():
            if isinstance(val,float):assert np.float32(val)==np.float32(b[n]),n
            elif isinstance(val,torch.Tensor):assert torch.equal(val,b[n]) and val.dtype==b[n].dtype,n
            else:assert val==b[n]
    rows=read(Path(cfg.front3_views))
    with patch.dict(sys.modules,{'diff_gaussian_rasterization':mock}):
        for v in rows:
            fx,fy=np.diag(v['K'])[:2]
            fx,fy=float(fx),float(fy)
            cx,cy=np.array(v['K'])[:2,2]
            P=projection(.01,1000.,cx,cy,fx,fy,480,320).T
            C=torch.tensor(v['T_source_world_from_camera'],dtype=torch.float32).reshape(4,4)
            V=torch.linalg.inv(C).T
            cam=SimpleNamespace(image_height=320,image_width=480,fx=fx,fy=fy,FoVx=2*math.atan(240/fx),
                 FoVy=2*math.atan(160/fy),world_view_transform=V,full_proj_transform=V@P,
                 projection_matrix=P,camera_center=C[:3,3])
            a,b,_,x=pair['raster'](cam,cfg,2,data)
            c,d,_,y=actual['draw'](cam,cfg,2,data)
            compare(a,c);compare(b,d)
            assert x.retains_grad and y.retains_grad
            checks+=1
    assert checks==597
    receipt=dict(views=checks,settings=sorted(a.keys()),fields=sorted(b.keys()),backend='CPU capture before CUDA',
       scope='Both wrappers receive identical legacy camera tensors, a fixed synthetic contiguous state, SH degree 2 and physical FoV. Values compared at float32 precision. Only constant black background allocation redirected to CPU. No kernel invocation or learning.',
       sources={str(f):sha(f) for f in source},script=sha(Path(__file__)))
    save(A/'records/raster_args.json',receipt)
    print(checks,receipt['settings'],receipt['fields'])
if __name__=='__main__':check()
