from isolate import *
import stage_space,fcntl
from types import SimpleNamespace
root,r=setup('road')
seal=verify('road')
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not Path('/dev/nvidia0').exists()
sys.path.insert(0,str(r/'code'))
import train,torch,road_masks as m
from front3_data import read_views
import numpy as np
from PIL import Image
args=read(r/'config_C.json')
assert not torch.cuda.is_available()
views=read_views(args['front3_views'],args['front3_views_sha256'])
counts={}
for c in m.sides:
    n=pos=0
    for i in range(199):
        if i%5==4: continue
        v=views[i,c]
        mask,k=m.fetch(i,c)
        with Image.open(v['instance']) as im:lid=np.array(im)
        s=np.load(v['semantic'],allow_pickle=False)
        with Image.open(v['valid']) as im: valid=np.array(im)>0
        selected=mask.numpy()
        old=valid&((np.isin(lid,args['dynamic_actor_ids'])&np.isin(s,(13,14,15,16,17,18)))|((lid==0)&(s<=10)))
        assert not np.any(selected & old) and np.all(valid[selected]) and np.all(s[selected]==0)
        n+=k
        if k and not pos:
            cam=SimpleNamespace(raw=i,camera_name=c,original_image=torch.zeros(3,320,480),valid_pixels=torch.from_numpy(old))
            x=torch.ones_like(cam.original_image,requires_grad=True)
            stats={}
            loss=m.add_road_gradient({'render_s':x},cam,0.,stats)
            loss.backward()
            assert torch.equal(x.grad>0,mask[None].expand_as(x)) and abs(loss.item()-.8*k/153600)<1.e-6
        pos+=int(k>0)
    counts[c]=[n,pos]
assert m.fetch.cache_info().currsize==320
with L.LOCK.open('rb') as slot:
    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert shutil.disk_usage(D).free>stage_space.floor['test_R']*2**30
    result=dict(seal=seal,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),counts=counts,torch=str(torch.__version__),masks=320,overlap=0,free=shutil.disk_usage(D).free)
    save(root/'preflight.json',result)
    print(result)
