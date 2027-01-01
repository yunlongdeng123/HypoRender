"""No scene, CUDA, data or drivers required."""
import torch
import visibility_runtime as v
def run():
    torch.set_num_threads(1)
    a=torch.tensor([.2,.7,.5],requires_grad=True)
    f=torch.zeros(3,23);f[:,-2]=torch.tensor([2.,5.,7.]);f[:,-1]=1
    marks=v.prefix_features(f,1.)
    assert marks.shape==f.shape and torch.equal(marks[:,-2:],f[:,-2:])
    # True front-to-back contribution, not a mean depth test.
    alpha=(a*torch.cumprod(torch.cat([a.new_ones(1),1.-a[:-1]]),0))@marks[:,:21]
    assert torch.all(alpha[1:]>=alpha[:-1])
    assert torch.allclose(alpha[v.BINS.index(5.)],a[0])
    grad,=torch.autograd.grad(v.penalty(alpha[v.BINS.index(5.)]),a)
    assert grad[0]>0 and not grad[1:].any()
    x=torch.tensor([0.,1.,2.,-5.,.1])
    r=torch.tensor([-3.,-1.,.5,1.,0.])
    assert torch.allclose(v.limit(x,r),torch.tensor([0.,0.,2.,-2.,.1]))
    lab=torch.full((6,6),255,dtype=torch.uint8);lab[0,0]=4
    kind=torch.zeros_like(lab)
    kind[1,1:5]=torch.tensor([1,2,3,4])
    idx=torch.zeros_like(lab,dtype=torch.long)+5
    w=(kind>0).float()
    valid=lab>0
    allow=torch.zeros_like(w);allow[1,3:5]=torch.tensor([.2,.5])
    p=torch.full((21,6,6),.53,requires_grad=True)
    vis=torch.full((2,6,6),.18,requires_grad=True)
    pos,neg,edge=v.terms(vis,p,lab,kind,idx,w,valid,allow,[4,8])
    pm,vm=torch.autograd.grad(pos+neg,(p,vis))
    assert vm[0,0,0]<0 and vm[1,0,0]==0 and not vm[:,1,1:3].any()
    assert pm[5,1,1]>0 and pm[5,1,2]>0 and pm.count_nonzero()==2
    assert (vm[:,1,3]>0).all() and not vm[:,1,4].any()
    assert vm.count_nonzero()==3 and edge>0
    x,y,other=[torch.tensor(1.,requires_grad=True) for _ in range(3)]
    screen=other*x;screen.retain_grad();screen.grad=torch.tensor(9.)
    z=screen+y
    term=v.isolate((-z,2*z,-.5*z),(x,y),screen)
    assert screen.grad==9.
    term.backward()
    assert x.grad==y.grad==-.5 and other.grad is None and screen.grad==9.
    assert torch.isfinite(v.penalty(torch.tensor(1.)))
    print('PASS prefix, rear, unknown, identity, allowances, bounded conflict, isolated gradient')
if __name__=='__main__':run()
