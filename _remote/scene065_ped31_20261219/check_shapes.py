"""Independent heldout sparse support. Do not load validation before freezing queries."""
from pathlib import Path
import os,json,numpy as np,torch
from core.spec import verify,ROOT,RUNTIME
from core.person import Person,read
from core.edge import extra

def summary(x):
    return dict(n=len(x),median=float(np.median(x)),p90=float(np.percentile(x,90)),
                within2=float((np.array(x)<=2).mean()))

@torch.no_grad()
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    key=verify()
    t=np.loadtxt(RUNTIME/'inputs/transform_matrix.txt')
    model=Person(t,'cpu')
    cameras=json.loads(Path(json.loads((RUNTIME/'config_C.json').read_bytes())['front3_views']).read_bytes())
    out={}
    for v in cameras:
        raw=v['raw']
        if v['camera']!='CAM_FRONT' or raw%5!=4:continue
        assert raw not in model.ranges
        query=model.world(raw)
        if query is None:continue
        x=query[0].numpy().astype(float)
        w=(x-t[:3,3])@np.linalg.inv(t[:3,:3]).T
        eye=np.asarray(v['T_source_world_from_camera'])
        h=(w-eye[:3,3])@eye[:3,:3]@np.asarray(v['K']).T
        out[raw]=(h[:,:2]/h[:,2:]-.5,query[2])
    d=read(ROOT/'observations/val.npz')
    more=extra('val')
    stats=[];errors=[];unscored=[]
    for k,r in enumerate(d['raw'].tolist()):
        a,b=d['offsets'][k:k+2]
        uv=np.vstack((d['uv'][a:b],more['uv'][more['raw']==r]))
        if not len(uv):continue
        if r not in out:unscored.append(r);continue
        pred,method=out[r]
        dist=np.linalg.norm(uv[:,None,:]-pred[None,:,:],axis=-1)
        stats.append(dict(raw=r,mode=method,measurement_to_query=summary(dist.min(1)),query_to_measurement=summary(dist.min(0))))
        errors.extend(dist.min(1))
    report=dict(binding=key,scope='Untrained 2D projected point proximity, no RGB, no prediction of opacity or occlusion',
                holdout=39,measured=len(stats)+len(unscored),missing_query=unscored,pooled_px=summary(errors),frames=stats)
    assert not model.opt.state and not torch.cuda.is_initialized()
    with (ROOT/'checks/shapes.json').open('x') as f:json.dump(report,f,indent=1,allow_nan=False)
    print(report['pooled_px'],unscored,[s for s in stats if s['raw']==139])
if __name__=='__main__':run()
