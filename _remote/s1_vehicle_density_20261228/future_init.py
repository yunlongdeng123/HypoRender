"""Independent future initialization arm. Not installed by P05.
Hook ResearchActors.canonicalize after the training runtime has been loaded.
All math is actor-local, after the archived transform and position constraint.
"""
import torch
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
def install_actor_scale(cls):
    from simple_knn._C import distCUDA2
    old=cls.canonicalize
    assert cls.__name__=='ResearchActors' and not getattr(old,'local_scale',False)
    def apply(self):
        result=old(self)
        assert not self.optimizer and self._xyz.is_cuda
        with torch.no_grad():
            self._scaling.copy_(local_log_sigma(self._xyz.detach(),self._actor_id,distCUDA2))
        return result
    apply.local_scale=True
    cls.canonicalize=apply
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
