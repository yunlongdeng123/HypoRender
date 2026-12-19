"""CPU integration of migrated S1 inputs. No renderer, weight load or optimizer step."""
import argparse
import contextlib
import gc
import gzip
import hashlib
import io
import json
import os
import resource
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import cv2
import numpy as np
import torch

P = Path(__file__).resolve().parents[1]
JOB = P.with_name(P.name+'_lean')
R = JOB/'runtime'
sys.path[:0] = [str(JOB), str(R/'code')]
from core import spec
from core.person import Person, protect_view
import train
import launch
import editable_models
import pair_losses
import front3_data
import kornia
from checkpoint import load
from scene import waymo_loader2 as loader
from utils import camera_utils as cu
from utils.hybrid30k_runtime import CameraSampler
from utils.paper_masks import load_dynamic_mask

class CpuFactories:
    """Redirect only device-annotated allocations in TrackBank and labels_of."""
    def __getattr__(self, name):
        fn = getattr(torch, name)
        if name not in ('tensor', 'zeros', 'as_tensor'):
            return fn
        def wrapped(*a, **kw):
            if kw.get('device') == 'cuda':
                kw['device'] = 'cpu'
            return fn(*a, **kw)
        return wrapped


def freeze(data, path):
    with gzip.open(path, 'wb', compresslevel=1) as f:
        torch.save(data, f, _use_new_zipfile_serialization=False)


def replay(args, cameras, bank, scratch):
    sampler = CameraSampler(args.seed, cameras)
    def draw(s):
        c, dt = s.select(cameras, args.lambda_self_supervision, args.frame_interval)
        assert c.raw % 5 != 4
        return (c.raw, c.camera_name, dt)
    first = [draw(sampler) for _ in range(600)]
    assert len(set(x[:2] for x in first[:480])) == 480
    person = Person(bank.transform, 'cpu')
    assert not person.opt.state and not bank.optimizer.state
    a, b = scratch/'a.pt', scratch/'b.pt'
    freeze(dict(sampler=sampler.capture(), human=person.capture(), bank=bank.state_dict()), a)
    state = load(a)
    cold = CameraSampler(args.seed, cameras)
    cold.restore(state['sampler'])
    fresh = Person(bank.transform, 'cpu')
    fresh.restore(state['human'])
    bank2 = train.native.TrackBank(args)
    bank2.load_state_dict(state['bank'], strict=True)
    freeze(dict(sampler=cold.capture(), human=fresh.capture(), bank=bank2.state_dict()), b)
    equal = launch.equal(a, b)
    for _ in range(1400):
        assert draw(sampler) == draw(cold)
    assert not fresh.opt.state and not bank2.optimizer.state
    return dict(coverage=480, saved_at=600, matched_draws=1400, latest_draw=2000, compared=equal,
                scope='CPU sampler and initial pedestrian and vehicle trajectories only')


class Stream:
    """Keep camera arrays file-backed on the 5 GiB host while the real loader fits PCA."""
    def __init__(self, args, scratch):
        self.args, self.tmp = args, scratch
        self.factory, self.resize = loader.CameraInfo, loader._lean_resize
        self.count = self.full = self.small = 0
        self.hash = hashlib.sha256()

    def remember(self, args, image, dynamic, sky, labels):
        self.source = image, dynamic, sky, labels
        return self.resize(args, image, dynamic, sky, labels)

    def info(self, **kw):
        ci = self.factory(**kw)
        image, dynamic, sky, labels = self.source
        assert (ci.width, ci.height) == (1920,1280)
        ref = ci._replace(image=image, dynamic_image=dynamic, sky_mask=sky, object_mask=labels)
        # Compare native post-resize tensors before calibration normalization.
        with patch.object(cu, 'Camera', NS):
            original = cu.loadCam(self.args, self.count, ref, 4)
            reduced = cu.loadCam(self.args, self.count, ci, 4)
        for name in ('image', 'dynamic_image', 'sky_mask', 'objects', 'pts_depth'):
            x, y = [np.asarray(getattr(c, name)) for c in (original, reduced)]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                raise RuntimeError((ci.image_name, name))
            self.hash.update(y.tobytes())
        for name in ('fx', 'fy', 'cx', 'cy', 'resolution', 'timestamp', 'image_name'):
            assert getattr(original, name) == getattr(reduced, name)
        self.full += sum(a.nbytes for a in self.source)
        self.source = None
        arrays = {}
        for field in ('image','dynamic_image','sky_mask','object_mask','pointcloud_camera'):
            a = getattr(ci,field)
            if field != 'pointcloud_camera':
                self.small += a.nbytes
            path = self.tmp/f'{self.count}_{field}.npy'
            np.save(path, a, allow_pickle=False)
            arrays[field] = np.load(path, mmap_mode='r+')
        self.count += 1
        return ci._replace(**arrays)


def read_data(args, scratch, result):
    stream = Stream(args, scratch)
    with patch.object(loader, 'CameraInfo', stream.info), patch.object(loader, '_lean_resize', stream.remember):
        data = loader.readWaymoInfo_add(args)
    assert stream.count == 199
    assert len(data.train_cameras) == 160 and len(data.test_cameras) == 39
    result['resize'] = dict(front_views=stream.count, original_bytes=stream.full, reduced_bytes=stream.small,
                            byte_identical=['rgb','dynamic_rgb','sky','instances','depth'],
                            tensor_bytes_sha256=stream.hash.hexdigest())
    result['points'] = dict(static=len(data.static_point_cloud.points), dynamic=len(data.dynamic_point_cloud.points))
    print('LOADER', result['resize'], flush=True)
    return data


def check(args, scratch, result):
    bank = train.native.TrackBank(args)
    assert len(bank.actor_ids)==16 and not bank.reliable_body[4::5].any()
    assert len(bank.body_boxes) and not any(bank.body_by_raw[k] for k in range(4,199,5))
    for raw in range(199):
        pos, q, avail = bank.pose((raw-99)*.02)
        assert torch.isfinite(pos).all() and torch.isfinite(q).all()
        assert torch.equal(bank.available[raw], avail)
    result['vehicle_bank'] = dict(actors=len(bank.actor_ids), poses=int(bank.available.sum()),
                                  train_boxes=len(bank.body_boxes), validation_body_boxes=0)
    print('BANK', result['vehicle_bank'],flush=True)
    data = read_data(args, scratch, result)
    gc.collect()
    front, training, holdout = [], [], []
    guarded = {}
    views = front3_data.PhysicalViews(args, bank.transform, None)
    errors = dict(rgb=0., depth=0., extrinsics=0.)
    for i, info in enumerate(data.train_cameras + data.test_cameras):
        cam = cu.loadCam(args, i, info, 4)
        raw = train.raw_of(cam)
        assert (raw%5!=4)==(i<160)
        front3_data.set_observation(cam, raw, 'CAM_FRONT', legacy_front=True)
        with np.load(R/f'cache/camera_{raw:03d}.npz',allow_pickle=False) as z:
            assert int(z['raw']) == raw
            for key, arr, target in [('rgb',cam.original_image,z['gt']), ('depth',cam.pts_depth,z['depth']),
                                     ('extrinsics',cam.world_view_transform.T,z['w2c'])]:
                delta = float(np.max(np.abs(arr.numpy()-target)))
                assert np.isfinite(delta) and delta < 1e-4,(raw,key,delta)
                errors[key] = max(errors[key], delta)
        cam.grid = cam.point_camera = cam.dynamic_image = None
        if i < 160:
            assert load_dynamic_mask(args.source_path,cam).shape==(1,320,480)
            front.append(cam)
        for name in front3_data.CAMERAS:
            v = cam if name=='CAM_FRONT' else views.camera(raw,name)
            assert tuple(v.original_image.shape)==(3,320,480)
            assert torch.isfinite(v.full_proj_transform).all()
            assert torch.isfinite(v.pts_depth).all() and v.pts_depth.min() >= 0
            if i<160:
                protect_view(v)
                guarded[name]=guarded.get(name,0)+int(v.person_guard.sum())
            # Keep only calibration and sampling metadata for the side views.
            dst = training if i<160 else holdout
            fields = ('raw','camera_name','image_name','image_path','world_view_transform',
                      'full_proj_transform','timestamp','image_width','image_height')
            dst.append(NS(**{k:getattr(v,k) for k in fields}))
    assert sorted((c.raw,c.camera_name) for c in training+holdout)==sorted(views.rows)
    assert len(training)==480 and len(holdout)==117 and guarded['CAM_FRONT']>0
    result.update(training=len(training), holdout=len(holdout), guard_pixels=guarded, front_cache_max_error=errors)
    print('VIEWS', guarded,errors,flush=True)
    static = NS(get_xyz=torch.from_numpy(data.static_point_cloud.points))
    with contextlib.redirect_stdout(io.StringIO()):
        sgcm = train.native.create_sgcm_controller(args.source_path, args, training_views=training, gaussians=static)
    assert len(sgcm.training_views)==480
    witnesses, stats = train.build_witnesses(NS(getTrainCameras=lambda:front),args,sgcm)
    assert all(k%5!=4 for k in stats['source_raws']) and all(k%5!=4 for k in witnesses)
    result['witnesses'] = {k:stats[k] for k in ('source_observed_points','witness_pixels','frames')}
    result['replay'] = replay(args, training, bank, scratch)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    out=parser.parse_args().output
    assert not sys.flags.optimize and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not torch.cuda.is_initialized() and spec.ROOT==JOB and not out.exists()
    result = dict(binding=spec.verify(), source_sha256=spec.sha(__file__), gpu_launches=0, optimizer_updates=0,
                  scope='File-backed CPU camera loader and metadata. CUDA allocations redirected to CPU.')
    args = train.OmegaConf.load(R/'config_C.json')
    assert Path(args.source_path)==R/'inputs' and not args.initialization
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    np.random.seed(args.seed)
    mesh = kornia.utils.create_meshgrid
    def grid(*a, **kw):
        return mesh(*a, **dict(kw, device='cpu'))
    with tempfile.TemporaryDirectory(dir=R/'tmp') as scratch, contextlib.ExitStack() as ctx:
        ctx.enter_context(patch.object(torch.Tensor, 'cuda', lambda t,*a,**kw:t.cpu()))
        ctx.enter_context(patch.object(kornia.utils, 'create_meshgrid',grid))
        for module in (editable_models, pair_losses):
            ctx.enter_context(patch.object(module, 'torch', CpuFactories()))
        with torch.no_grad():
            check(args, Path(scratch), result)
    assert not torch.cuda.is_initialized() and spec.verify()==result['binding']
    result.update(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,status='CPU_LOADER_PASSED')
    with out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result, flush=True)


if __name__=='__main__':
    main()
