"""Check sign with official CP and verify actual inverse-grid displacement at sensor observations."""
from isolate import *
import numpy as np
from types import SimpleNamespace
def check(name):
    root,r=setup(name)
    seal=verify(name)
    import variants as v
    g=v.g
    op=v.op
    errors=[]
    for raw,f,K,V,cal,xy,ok in v.rows(name):
        a=np.load(r/f'front_grid/{raw:03}.npy')
        assert np.max(abs((a[:,:,:2]+1)*[240,160]-.5-xy))<.0001
        xyz,cp,_,_=op.g.returns(f,raw==0)
        i,s=np.nonzero(cp[:,:,0]==1)
        obs=cp[i,s,1:].astype('d')
        uv=(obs+.5)/4-.5
        q=xyz[i]@V[:3,:3].T+V[:3,3]
        dt=cal['duration']*(.5-(obs[:,0]+.5)/1920)
        def project(x):return op.project(x,K)-.5
        old=project(q)
        if name=='readout':
            def move(sign):return np.stack(v.optical(cal,*q.T,sign*dt),axis=1)
        else:
            def move(sign):
                M=np.linalg.inv(V@cal['c2w']) if sign==1 else V@cal['c2w']
                return q@M[:3,:3].T+M[:3,3]
        a,b=move(1),move(-1)
        sample=((q[:,2]>1)&(a[:,2]>1)&(b[:,2]>1)&(uv>=0).all(1)&(uv<=[479,319]).all(1))
        x,y=np.rint(uv[sample]).astype(int).T
        diff=xy[y,x]-g.sensor[y,x]
        errs=[op.norm(z) for z in ((old-uv)[sample],(project(a)-uv)[sample],(project(b)-uv)[sample],(old-uv)[sample]-diff)]
        errors.append(np.stack(errs,1).astype('f'))
    result=op.summary(np.concatenate(errors),['old','forward','reversed','grid'])
    assert len(errors)==160
    result.update(views=len(errors),build=seal,unit='480x320 pixels',split='train')
    save(root/'cp.json',result)
    print(result)

def test(name):
    root,r=setup(name)
    sys.path.insert(0,str(r/'code'))
    import train,torch,rendering
    assert not torch.cuda.is_available()
    torch.manual_seed(5)
    for raw in [0,45,118,198]:
        cam=SimpleNamespace(raw=raw)
        x=torch.rand((3,320,480),requires_grad=True)
        d=dict(render=x,render_s=x,render_d=x*2,depth=x[0],alpha=x[1])
        before=d.copy()
        rendering.front_rgb_sensor(cam,d)
        assert d['depth'] is before['depth'] and d['alpha'] is before['alpha']
        assert torch.equal(d['render']*2,d['render_d'])
        d['render'].sum().backward()
        assert torch.isfinite(x.grad).all() and (x.grad>0).any()
        mask=cam.legacy_grid[1][0]
        assert torch.equal(d['render'][:,~mask],x[:,~mask])
    result=dict(build=verify(name),finite_gradient=True,outside_exact=True,depth_alpha_same=True,examples=4)
    save(root/'preflight.json',result)
    print(result)
if __name__=='__main__':
    (check if sys.argv[2]=='cp' else test)(sys.argv[1])
