"""Read-only replay of the coupled static initialization, camera and gradient paths on CPU."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cover_beams import *
import cover_runtime as cr
import torch
torch.set_num_threads(1)
from rolling import solve as production
def test():
    z=cr.read('overlay.npz')
    origin=arrays(I/'seeds/native_capture_mask.npz')['xyz_model']
    n=len(origin)
    m=NS(_xyz=torch.tensor(origin),_rotation=torch.zeros(n,4),_scaling=torch.zeros(n,3),
        _features_dc=torch.zeros(n,1,3),_t=torch.zeros(n,1),_opacity=torch.zeros(n,1),
        research_uid=torch.arange(n),optimizer=NS(state={}))
    tr=NS(apply_capture_mask=lambda s,*args:{'base':True},route=lambda p,c,r,*args:(r,None))
    cr.install(tr)
    init=tr.apply_capture_mask(m)
    assert init['base']
    original=torch.tensor(origin)
    changed=(m._xyz!=original).any(dim=1)
    assert np.array_equal(np.flatnonzero(changed.numpy()),z['rows'])
    assert torch.allclose(m._opacity[changed].sigmoid(),torch.full((int(changed.sum()),1),.1))
    assert not sr.reject_static(sr.bank(),m._xyz[changed].numpy()).any()
    rec=z['observations']
    for i in range(199):
        pts,pose=scan(i)
        a=rec[rec['raw']==i]
        blocked=arrays(sr.candidate(i))['blocked']
        assert not np.isin(a['beam'],blocked).any()
        np.testing.assert_allclose(a['xyz'],model(world(pts[a['beam']],pose))/scale,atol=5e-6,rtol=0)
        b=rec[rec['ref']==i]
        assert not np.isin(b['other'],blocked).any()
        np.testing.assert_allclose(np.linalg.norm(b['xyz']-model(world(pts[b['other']],pose))/scale,axis=1),b['dist'],atol=6e-6,rtol=0)
    print('init pass',init,flush=True);space()
    results=Counter();diff=0.
    for i in range(199):
        for k,c in enumerate(CAMS):
            sensor=SENS[i,c]
            u=dict(sensor,twist=torch.tensor([sensor['v'],sensor['omega']],dtype=torch.float64))
            K,P=geom(i,k);y,x=np.mgrid[-.36:.37:.06,-.53:.54:.05]
            q=np.stack([x,y,np.ones_like(x)],2).reshape(-1,3)*np.linspace(1,80,x.size)[:,None]
            output,_=production(torch.tensor(q),None,u,1.,not k)
            err=float(np.abs(output.numpy()-solve(q,sensor,not k)).max())
            assert err<1.e-10
            diff=max(diff,err)
            lab=labels(i,k)['train'].reshape(-1)
            pix,z0,road,extra=cr.supervision(i,c)
            assert np.all((lab[pix]==0)|(lab[pix]==255))
            assert np.all((lab[road]==0)|(lab[road]==255))
            assert np.all(lab[extra]==255)
            assert torch.isfinite(z0).all() and (z0>=.5).all() and (z0<=80).all()
            results.update(views=1,rays=len(pix),road=len(road),extra=len(extra))
            if i not in (0,79,154,198):continue
            a=torch.full((1,320,480),.25,requires_grad=True)
            depth=torch.zeros_like(a)
            depth.reshape(-1)[pix]=z0+.3
            depth.requires_grad_()
            rgb=torch.zeros(3,320,480,requires_grad=True)
            cam=NS(raw=i,camera_name=c,original_image=torch.ones_like(rgb))
            p=dict(static_alpha=a,static_depth=depth*a*scale,render_s=rgb)
            stats={};loss,clean=tr.route(p,cam,0.,stats,NS(bank=NS(scale=scale)),None,False)
            loss.backward()
            assert torch.isfinite(a.grad).all() and torch.isfinite(depth.grad).all() and clean is None
            assert (a.grad.reshape(-1)[pix]<0).all() and (depth.grad.reshape(-1)[pix]>0).all()
            assert (rgb.grad.reshape(3,-1)[:,extra]<0).all() and int(torch.count_nonzero(rgb.grad))==3*len(extra)
            results.update(gradient_views=1,nonzero_extra_gradients=len(extra))
        if i%60==0:print(i,results,flush=True);space()
    assert not torch.cuda.is_initialized()
    return dict(status='PASS',static=init['static_support'],overlay=cr.manifest()['initial'],
                max_sensor_error_m=diff,checked=results,sha={p.name:digest(p) for p in [
                N/'manifest.json',HERE/'cover_beams.py',HERE/'cover_build.py',HERE/'cover_runtime.py',
                HERE/'rolling.py',Path(__file__)]},nearest=cr.manifest()['nearest_m'],cameras=cr.manifest()['cameras'])
if __name__=='__main__':
    assert sys.argv[1:] in (['--write'],['--verify'])
    result=test()
    if sys.argv[1]=='--verify':assert (N/'cover_test.json').is_file()
    print('PASS',report('cover_test.json',result),result['checked']);space()
