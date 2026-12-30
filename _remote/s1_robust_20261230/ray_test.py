"""CPU forward/gradient tests and sensor projection residuals for low-speed rays."""
from pathlib import Path
import sys,os,hashlib,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import torch
import numpy as np
from exposure import project,scan_segment
Q=Path('/root/autodl-tmp/_wsjob')/HERE.name
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def stats(x):
    x=np.asarray(x)
    return dict(n=len(x),mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.percentile(x,95)))
def run():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    ray=Q/'ray_inputs.npz'
    with np.load(ray) as raw:
        r=raw['records'];p=torch.from_numpy(raw['params']);u=torch.from_numpy(raw['inputs'])
    lens=p[u[:,5].long()];x=u[:,:3];target=u[:,3:5]
    assert len(x)==30056 and len(r)==232 and max(r[:,-1])<.1
    mid=(x[:,:2]/x[:,2:]*lens[:,6:8]+lens[:,8:10])*.5
    corrected,dt,err,ok=project(x,0*x,lens)
    assert ok.all() and torch.isfinite(corrected).all() and err.max()<1e-7
    residual=torch.stack([torch.linalg.vector_norm(t-target,dim=1) for t in (mid,corrected)],1).numpy()
    def check():
        j=torch.arange(0,len(x),len(x)//3)[:3]
        pts=x[j].requires_grad_();vel=torch.tensor([[7.,1.,.5],[-2.,3.,0.],[0.,0.,0.]],dtype=x.dtype,requires_grad=True)
        bias=torch.tensor(0.,dtype=x.dtype,requires_grad=True)
        assert torch.autograd.gradcheck(lambda p,v,c:project(p,v,lens[j],c)[0],(pts,vel,bias),eps=1e-6,atol=3e-5)
        a=pts.detach().clone().requires_grad_();b=(a.detach()+vel.detach()*.1).requires_grad_()
        t=torch.full((len(a),),.05,dtype=x.dtype,requires_grad=True)
        fn=lambda l,h,q:project(*scan_segment(l,h,torch.zeros_like(q),torch.full_like(q,.1),q),lens[j])[0]
        assert torch.autograd.gradcheck(fn,(a,b,t),eps=1e-6,atol=3e-5)
        try:fn(a,b,t+.2)
        except ValueError:pass
        else:raise AssertionError('extrapolation')
        still=lens[j].clone();still[:,15:17]=0.
        torch.testing.assert_close(project(pts,vel,still)[0],mid[j])
        assert not project(-pts,vel,still)[3].any()
        return ['point_velocity_clock_gradcheck','adjacent_scan_gradcheck','reject_extrapolation','global_shutter','behind_camera']
    tests=check()
    results={}
    rows=[]
    for i,tag,cid,start,end,speed in r:
        a,b=int(start),int(end)
        rows.append(dict(actor=f'a{int(tag-1)}',raw=int(i),cam=int(cid-1),speed=float(speed),
            mean_offset=(corrected[a:b]-mid[a:b]).mean(0).tolist(),mean_error=residual[a:b].mean(0).tolist(),
            dt_ms=float(dt[a:b].mean()*1000),n=b-a))
    for name,tag in [('a3',4),('a7',8)]:
        results[name]={}
        for camera,cid in [('front',1),('right',3)]:
            cases=[(int(a),int(b)) for i,t,c,a,b,v in r if t==tag and c==cid]
            values=np.concatenate([residual[a:b] for a,b in cases])
            results[name][camera]=dict(cases=len(cases),central=stats(values[:,0]),rolling=stats(values[:,1]))
    doc=dict(sources={f.name:sha(f) for f in [ray,HERE/'ray_inputs.py',HERE/'exposure.py',Path(__file__)]},measurements=len(x),
        distinct_beam_time=len(x)//2,valid=int(ok.sum()),tests=tests,maximum_speed=float(max(r[:,-1])),
        maximum_time_error_s=float(err.max()),device=str(x.device),results=results,rows=rows,
        definition='Waymo TOP shared first returns on a3/a7. Fixed measured world point vs official static CP, rectified half-native pixels. No RGB alignment, actor velocity or learnt corrections. Forward solve uses only rig and point, no observed column. Same camera-projection family as the references and prior point selection.')
    data=json.dumps(doc,allow_nan=False,separators=(',',':'))+'\n'
    dest=HERE/'ray_test.json'
    if dest.exists():assert dest.read_text()==data
    else:dest.write_text(data)
    print(results,tests)
if __name__=='__main__':run()
