"""Run the physical camera on CPU with pinned S1 layers and compare to the CPU solver."""
import hashlib, importlib.util, os, sys
from pathlib import Path
from types import MethodType, SimpleNamespace
import numpy as np
import cv2
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from appearance.replay import Frozen,A,PIN,DST
from appearance.runtime import Appearance
from appearance import capture as m
from appearance.capture import CAMS,TRAIN,HELD,sha,read,save
torch.set_num_threads(1)
cv2.setNumThreads(1)


def lib_camera():
    base = A/'runtime/engine'
    p = base/'scene/cameras.py'
    assert sha(p)=='4917a2753f902995a438ecd6c1b5f794fe3f6114fed5ae9357bb7fbcad065cae'
    sys.path.insert(0,str(base))
    spec = importlib.util.spec_from_file_location('appearance_camera', p)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib


class Deferred:
    """Substitute recorded values for the frozen rasterizer and cube texture sample."""
    def __init__(self,old):
        self.old = old
        self.scene = SimpleNamespace(inner=SimpleNamespace(physical_views=old.pv))
        self.camlib = lib_camera()

    def load(self,i,c):
        camera = self.old.get_physical(i,c)
        self.packet = self.old.render(camera,aux=False)
        self.camera = camera
        self.called = 0
        # Exactly the same physical K, extrinsics, CPU meshgrid and ray generator.
        camera.grid = self.camlib.kornia.utils.create_meshgrid(320,480,normalized_coordinates=False,device='cpu')[0]
        camera.c2w = torch.as_tensor(self.camlib.getWorld2View2(camera.R,camera.T,np.zeros(3),1.)).inverse()
        camera.image_height,camera.image_width = 320,480
        fn = MethodType(self.camlib.Camera.get_world_directions,camera)
        def dirs(training):
            self.called += 1
            return fn(training)
        camera.get_world_directions = dirs
        return camera

    def env(self,dirs):
        assert self.called==1 and dirs.shape==(320,480,3)
        return self.packet['env_rgb'].movedim(0,-1)

    def render(self,camera,*,training,env_rgb=None,aux=False):
        assert camera is self.camera and not training and not aux
        if env_rgb is not None:
            assert torch.equal(self.packet['env_rgb'],env_rgb)
        return self.packet


def test_physical(old,op):
    adapter = Deferred(old)
    channels = max_error = 0
    diff_sum = 0.
    with torch.no_grad():
        for i in HELD:
            for c in CAMS:
                cam = adapter.load(i,c)
                assert op.render(adapter,cam,enabled=False) is adapter.packet and adapter.called==0
                result = op.render(adapter,cam)
                assert adapter.called==1
                assert all(result[k] is v for k,v in adapter.packet.items())
                x = result['display_rgb'].permute(1,2,0).numpy()
                assert np.isfinite(x).all()
                a = np.rint(x.clip(0,1)*255).astype('B')
                target = cv2.imread(str(DST/'pred'/f'{i:03}_{c}.png'))[:,:,::-1]
                e = abs(a.astype(int)-target)
                diff_sum += e.mean()
                channels += int((e>0).sum())
                max_error = max(max_error,int(e.max()))
        print('physical',channels,max_error,diff_sum/117,flush=True)
    assert max_error<=1 and diff_sum/117<1e-3
    return dict(views=117,geometry_and_raw_fields_preserved=True,bypass_identity=True,
                one_ray_draw_per_enabled_query=True,max_lsb=max_error,mean_lsb=diff_sum/117,
                different_channels=channels,channels=117*320*480*3)


def source_dirs(row):
    y,x = np.indices((320,480))
    R = np.asarray(row['T_source_world_from_camera'])[:3,:3]
    a = np.stack((x+.5,y+.5,np.ones(x.shape)),-1) @ (R@np.linalg.inv(row['K'])).T
    return torch.from_numpy(a)


def test_grad(op):
    torch.manual_seed(650)
    source = torch.rand(2,3,3,dtype=torch.double)
    x = torch.rand(3,2,3,dtype=torch.double,requires_grad=True)
    a = torch.rand(1,2,3,dtype=torch.double,requires_grad=True)
    env = torch.ones_like(x)
    extras = dict(depth=object(),feature=object(),actor_ids=object(),shadow=object(),render_s=object(),render_d=object())
    package = dict(render=x,env_rgb=env,alpha=a,**extras)
    f = lambda u,v:op(dict(package,render=u,alpha=v),source,CAMS[-1],scene_grad=True)['display_rgb']
    assert torch.autograd.gradcheck(f,(x,a))
    out = op(package,source,CAMS[-1])
    assert all(out[k] is v for k,v in package.items())
    assert op(package,source,CAMS[-1],enabled=False) is package
    try:
        op(out,source,CAMS[0])
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate correction')
    try:
        op.training_terms(out,HELD[0],CAMS[0],x,a,env)
    except ValueError:
        pass
    else:
        raise AssertionError('held RGB accepted')
    # The default calibration training graph must not reach scene opacity or RGB.
    out['display_rgb'].sum().backward()
    assert a.grad is None and x.grad is None
    op.zero_grad(set_to_none=True)
    return dict(scene_gradcheck=True,scene_detached_by_default=True,held_rejected=True,duplicate_rejected=True)


def test_terms(old,op):
    # Compare the full differentiable loss with independently computed normal equations.
    rows = m.views()
    total = 0.
    first = True
    for c in CAMS:
        for i in TRAIN:
            cam = old.get_physical(i,c)
            r = rows[i,c]
            pkg = old.render(cam)
            target = torch.from_numpy(cv2.imread(r['image'])[:,:,::-1].astype('d')/255).movedim(-1,0)
            valid = torch.from_numpy(cv2.imread(r['valid'],0)>0)
            sky = torch.from_numpy(np.load(r['semantic'],allow_pickle=False)==10)
            with torch.set_grad_enabled(first):
                img = op(pkg,source_dirs(r),c)
                pix,diff = op.training_terms(img,i,c,target,valid,sky)
                assert pix.isfinite() and diff.isfinite()
                total += float(pix+diff)
                if first:
                    for part in (pix,diff):
                        dg,dh = torch.autograd.grad(part,(op.grid,op.response),retain_graph=True)
                        assert dg.isfinite().all() and dh.isfinite().all() and dg.norm()>0 and dh.norm()>0
                        assert not dh[1:].any()
                    first = False
        print('training objective',c,total,flush=True)
    total += float(op.prior().detach())
    ref = read(DST/'fit.json')['iterations'][-1]['objective']
    print('objective delta',total-ref,flush=True)
    assert abs(total-ref)<1e-6
    return dict(views=480,objective=total,solver_objective=ref,absolute_delta=abs(total-ref),
        nonzero_finite_rgb_and_sky_pair_gradients=True,sensor_gradient_is_local=True)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    try:
        Appearance(DST,'0'*64)
    except ValueError:
        pass
    else:
        raise AssertionError('stale checkpoint accepted')
    old = Frozen()
    op = Appearance(DST,PIN)
    assert not list(op.parameters())
    physical = test_physical(old,op)
    learn = Appearance(DST,PIN,trainable=True)
    graph = test_grad(learn)
    terms = test_terms(old,learn)
    assert old.n==597
    stats = read(DST/'capture.json')
    report = dict(checkpoint=PIN,cpu_only=True,raw_frames=597,physical=physical,graph=graph,
        training=terms,stale_checkpoint_rejected=True,projected_cache_bytes=stats['projected_bytes'],
        pin=stats['views_sha'],raw_replay_max=stats['raw_replay_max'],metrics=read(DST/'metrics.json'),
        code={p.name:sha(p) for p in Path(__file__).resolve().parent.glob('*.py')},
        files={k:sha(DST/(k+'.json')) for k in ('capture','fit','metrics','predictions')},
        scope='A frozen layered RGB, real PhysicalViews assembly, CPU camera container, production ray generation. No GPU rasterization or optimizer updates in this audit.')
    save(Path(__file__).resolve().parent/'baseline_test.json',report)
    print('verified',report['files'],flush=True)


if __name__=='__main__':
    main()
