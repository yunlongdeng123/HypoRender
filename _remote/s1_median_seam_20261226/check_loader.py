"""Verify the timing-only change in 199 front views using native loadCam before Camera construction."""
import numpy as np,cv2,torch,json,ast,hashlib
from types import SimpleNamespace as NS
from pathlib import Path
from PIL import Image
from compact_io import compact
W=Path('/root/autodl-tmp/_wsjob')
K=Path(__file__).resolve().parent
B=W/'s1_road_fov_20261225/road/runtime'
cv2.setNumThreads(1);torch.set_num_threads(1)
assert not torch.cuda.is_available()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
src=B/'engine/utils/camera_utils.py'
assert sha(src)=='4c980cf64de0ebf521efe718f9e9ad0977ad476022f2bc979e3dd0af32135759'
args=NS(**json.loads((B/'config_C.json').read_bytes()))
assert args.resolution==-1 and args.resolution_scales==[4] and args.including_dynamic
scope=dict(torch=torch,cv2=cv2,CameraInfo=NS,np=np,Camera=lambda **kw:kw)
f=next(x for x in ast.parse(src.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='loadCam')
exec(compile(ast.Module(body=[f],type_ignores=[]),str(src),'exec'),scope)
test=compact(NS);dig=hashlib.sha256()
v=json.loads(Path(args.front3_views).read_bytes())
def run(i):
    root=B/'inputs'
    fn=f'0065{i:03}.png'
    def read(p,rgb=False):
        with Image.open(root/p/fn) as im:return np.asarray(im.convert('RGB'))/255. if rgb else np.array(im)
    view=next(x for x in v if x['raw']==i and x['camera']=='CAM_FRONT')
    K=np.array(view['K'])*4
    p=np.array(view['T_source_world_from_camera'])
    # Probe unchanged projection fields; the sampled 3D coordinates here are test points.
    info=dict(uid=i,R=p[:3,:3],T=p[:3,3],FovX=0.,FovY=0.,image=read('image/image_0',True),
         image_name=fn,image_path=str(root/'image/image_0'/fn),width=1920,height=1280,timestamp=view['model_timestamp'],
         pointcloud_camera=np.array([[0.,0.,1.],[0.,1.,4.],[3.,1.,10.]]),fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],
         sky_mask=(read('sky/sky_0')>0).astype('f'),object_mask=read('mask/mask_0/Annotations').astype('f'),
         dynamic_image=read('dynamic_image/dynamic_image_0',True),pointcloud_front=None,pointcloud_left=None,
         pointcloud_right=None,pointcloud_back=None,bbx_info_1=None)
    a,b=[scope['loadCam'](args,i,fn(**info),4) for fn in (NS,test)]
    assert set(a)==set(b)
    for k in a:
        x,y=a[k],b[k]
        if isinstance(x,(np.ndarray,torch.Tensor)):
            assert x.dtype==y.dtype and np.array_equal(x,y),(i,k)
            dig.update(np.asarray(x).tobytes())
        else:assert x==y,(i,k)
    return sorted(a)
for i in range(199):
    fields=run(i)
    if i%25==0:print(i,flush=True)
meta=dict(frames=199,fields=fields,max_abs=0,arrays_sha256=dig.hexdigest(),camera_utils=sha(src),adapter=sha(K/'compact_io.py'),test=sha(Path(__file__)),depth_fixture=True)
(K/'records/loader.json').write_text(json.dumps(meta,indent=1)+'\n')
print(meta)
