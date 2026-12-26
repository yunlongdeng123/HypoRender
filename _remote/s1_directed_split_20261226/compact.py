"""Apply loadCam's one native resize before buffering, leaving intrinsics unchanged."""
import sys,os,cv2,numpy as np
from pathlib import Path
import run
from run import m,K,F
cv2.setNumThreads(1)
r=m.ROOT/'runtime'
arg=m.read(r/'config_C.json')
assert arg['resolution_scales']==[4] and arg['resolution']==-1
sys.path.insert(0,str(r/'code'))
import train,torch
import scene.waymo_loader2 as loader
orig=loader.CameraInfo
sizes=[]
def compact(*args,**kw):
    assert not args
    wh=(kw['width']//4,kw['height']//4)
    assert wh==(480,320)
    for k in ['image','dynamic_image','sky_mask','object_mask']:
        a=kw.get(k)
        if a is not None and a.shape[:2]!=wh[::-1]:
            kw[k]=cv2.resize(a,wh,interpolation=cv2.INTER_NEAREST if k=='object_mask' else cv2.INTER_LINEAR)
    sizes.append(wh)
    return orig(**kw)
loader.CameraInfo=compact
import split_gpu
attach=split_gpu.attach
@torch.no_grad()
def audited(b,plan):
    assert len(sizes)==199
    errors=[]
    for i,k in [(69,2),(94,1),(94,3),(134,3)]:
        cam=b.scene.get_physical(i,m.CAM[k])
        pred=b.render(cam,aux=False)['render']
        rgb=np.rint(pred.clamp(0,1).cpu().numpy().transpose(1,2,0)*255).astype(int)
        x=np.load(m.H/'p01'/f'{i:03}_{k}.npz')['keep']
        d=abs(rgb-x)
        errors.append([i,k,int(d.max()),float(d.mean())])
        assert d.max()<=1 and d.mean()<.0001,errors
    print('baseline_replay',errors,flush=True)
    m.save(K/'records/compact.json',dict(boot=m.boot(),source=m.sha(Path(__file__)),frames=len(sizes),resolution=[480,320],
          replay=errors,limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()))
    return attach(b,plan)
split_gpu.attach=audited
run.run()
