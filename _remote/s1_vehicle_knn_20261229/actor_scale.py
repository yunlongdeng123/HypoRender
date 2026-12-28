"""B1 only. Refit initial isotropic widths after motion compensation, before optimizer construction."""
from pathlib import Path
import hashlib,random,pickle,json
import torch
import numpy as np
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def snapshot(m):
    keys=('_actor_id','_xyz','_t','_scaling','_opacity','_features_dc','_features_rest','_velocity','_scaling_t','_rotation')
    return {k:hashlib.sha256(getattr(m,k).detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k in keys}
def rng():
    return hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state(),
           torch.get_rng_state().numpy(),torch.cuda.get_rng_state().cpu().numpy()),protocol=4)).hexdigest()
def install(cls,out):
    from simple_knn._C import distCUDA2
    original=cls.canonicalize
    assert cls.__name__=='ResearchActors' and not getattr(original,'local_scale',False)
    assert out.name in ('test_R','formal_R')
    @torch.no_grad()
    def apply(model):
        result=original(model)
        assert not model.optimizer and model._xyz.is_cuda and model._xyz.shape==(672078,3)
        path=out/'actor_scale.json'
        assert not path.exists()
        before=snapshot(model)
        state=rng()
        ids=model._actor_id
        scale=float(model.bank.scale)
        a=model._scaling[:,0].exp().cpu().numpy()/scale
        sigma=local_log_sigma(model._xyz.detach(),ids,distCUDA2)
        assert sigma.shape==model._scaling.shape and torch.isfinite(sigma).all()
        assert torch.equal(sigma,sigma[:,:1].expand_as(sigma))
        b=sigma[:,0].exp().cpu().numpy()/scale
        data={}
        for t in ids.unique(sorted=True):
            use=ids==t
            x=model._xyz[use].cpu().numpy().astype(np.float64)
            # Independent brute-force nearest distances for deterministic rows, including the 7-point car.
            idx=np.linspace(0,len(x)-1,min(len(x),9)).round().astype(int)
            ref=[]
            for i in idx:
                d2=np.square(x-x[i]).sum(1)
                d2[i]=np.inf
                ref.append(np.sqrt(max(1.e-7,np.partition(d2,2)[:3].mean()))/scale)
            old,new=a[use.cpu().numpy()],b[use.cpu().numpy()]
            err=float(np.max(np.abs(new[idx]-ref)))
            np.testing.assert_allclose(new[idx],ref,rtol=2e-4,atol=2e-6)
            q=lambda u:(np.percentile(u,[10,50,90,99])*100).tolist()
            data[f'a{int(t)-1}']=dict(n=len(x),merged_cm=q(old),local_cm=q(new),floor=int((new<=np.sqrt(1.e-7)/scale*1.00001).sum()),
                shrunk2=int((old>2*new).sum()),grew2=int((new>2*old).sum()),checked=len(idx),max_error_m=err)
        assert len(data)==16
        model._scaling.copy_(sigma)
        after=snapshot(model)
        assert [k for k in after if before[k]!=after[k]]==['_scaling']
        assert rng()==state and len(b)==672078 and b.dtype==np.float32
        p=out/'local_sigma.npy'
        with p.open('xb') as f:np.save(f,b,allow_pickle=False)
        path.write_text(json.dumps(dict(code=digest(__file__),before=before,after=after,only_scaling=True,random_state=state,
            model_per_meter=scale,local_sigma_sha256=digest(p),quantiles=[10,50,90,99],actors=data),allow_nan=False,indent=1)+'\n')
        print('KNN_CHECK',out.name,digest(path),data['a17'],flush=True)
        return result
    apply.local_scale=True
    cls.canonicalize=apply
def local_log_sigma(xyz,tag,knn):
    assert xyz.shape==(len(tag),3) and tag.ndim==1
    assert not xyz.requires_grad
    out=torch.empty_like(xyz)
    for t in torch.unique(tag,sorted=True):
        rows=torch.where(tag==t)[0]
        if len(rows)<4:
            raise ValueError('Actor lacks four points for the original three-neighbor rule')
        d2=knn(xyz[rows].contiguous()).flatten()
        assert len(d2)==len(rows) and (d2>=0).all() and torch.isfinite(d2).all()
        out[rows]=torch.sqrt(d2.clamp_min(1.e-7)).log().unsqueeze(1)
    return out
def test():
    assert not torch.cuda.is_available()
    def cpu_knn(x):
        return torch.cdist(x,x).square().sort(dim=1).values[:,1:4].mean(1)
    base=torch.tensor([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[3.,0.,0.]])
    tags=torch.tensor([4]*4+[18]*4)
    xyz=torch.cat((base,base*.00001))
    clone=xyz.clone()
    s=local_log_sigma(xyz,tags,cpu_knn).exp().square()
    assert torch.equal(xyz,clone) and torch.allclose(s[:4,0],torch.tensor([14.,6.,6.,14.])/3)
    assert torch.allclose(s[4:],torch.full((4,3),1.e-7),atol=1.e-11)
    assert torch.equal(s[:,:1].expand_as(s),s)
    p=torch.tensor([2,4,6,0,7,1,3,5])
    assert torch.equal(s[p],local_log_sigma(xyz[p],tags[p],cpu_knn).exp().square())
    print('PASS: isolated neighbors, mean squared distance, floor, row alignment, order, input unchanged.')
if __name__=='__main__':test()
