"""Independent Scene 692 adapter. Run audit on CPU before any explicit GPU stage.

Retain the original 35K checkpoint, supervised data and split. Use the shared
pinhole projection, raw roster and per-exposure interpolation for either canvas.
The existing 692 packets already include the original ego rolling correction.
They are never resampled by this adapter.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F
import capture

ROOT = Path('/root/autodl-tmp/_wsjob')
BASE = ROOT / 'scene692_rebuild'
DEST = ROOT / 's1_unified_20261223'
RECEIPT = DEST / 'bridge692.json'
sys.path.insert(0, str(BASE/'hires'))
import experiment as training
import views
import network

if views.HERE != BASE/'hires' or network.B != BASE:
    raise ImportError('Wrong 692 source. Use the standalone adapter process.')


def identity():
    """The original verifier binds the seed, poses, rasterizer, 35K and both packet banks."""
    original = training.check_inputs()['binding']
    return dict(original=original, capture=training.digest(Path(capture.__file__)),
                adapter=training.digest(Path(__file__)), actor=network.PIN,
                checkpoint=training.SOURCE_SHA)


def clock():
    values = []
    for raw in range(198):
        with np.load(BASE/'data'/f'{raw:03}.npz') as packet:
            values.append(packet['times'])
    t = np.stack(values)
    assert t.shape == (198, 3) and np.all(np.diff(t, axis=0) > 0)
    return t


def slerp(first, second, alpha):
    """Shortest arc for each rotation. Keep untouched entries exactly at the anchor."""
    changed = alpha != 0
    out = first.copy()
    a, b = first[changed], second[changed]
    inc = Rotation.from_matrix(b @ a.transpose(0, 2, 1)).as_rotvec()
    out[changed] = Rotation.from_rotvec(inc * alpha[changed, None]).as_matrix() @ a
    return out


class Slice:
    """Read-only overlay of the original bank with a single physical time sample."""
    def __init__(self, source, **data):
        self.source = source
        self.__dict__.update(data)

    def __getattr__(self, name):
        return getattr(self.source, name)


class PosedWalker(Slice):
    sample = network.Walker.sample


class PosedBank(Slice):
    walker = network.Bank.walker
    state = network.Bank.state


class Exposure:
    def __init__(self, times, device='cpu'):
        brackets = [capture.interpolation(times[:, 0], i, t)
                    for i, row in enumerate(times) for t in row]
        lo, hi = np.array([v[:2] for v in brackets]).T
        alpha = np.array([v[2] for v in brackets])
        raw = np.repeat(np.arange(198), 3)
        assert np.all((lo == raw) | (hi == raw))
        assert np.all(lo[::3] == hi[::3]) and (0 <= alpha).all() and (alpha <= 1).all()
        # Express as a displacement from the raw anchor, even for earlier exposures.
        other = np.where(raw == lo, hi, lo)
        step = np.where(raw == lo, alpha, 1 - alpha)
        motion = np.load(BASE/'motion.npz')
        avail = motion['avail']
        live = avail[raw]
        both = live & avail[other]
        scale = step[:, None] * both
        T = motion['T']
        target = T[raw].copy()
        target[:, :, :3, 3] += scale[:, :, None] * (T[other, :, :3, 3] - target[:, :, :3, 3])
        target[:, :, :3, :3] = slerp(T[raw, :, :3, :3], T[other, :, :3, :3], scale)
        assert np.array_equal(target[~both], T[raw][~both])
        assert np.array_equal(target[::3], T)
        v = np.load(BASE/'pose/rig.npz')
        assert not v['measured'][4::5].any() and v['valid'].all()
        # Keep the skeleton anchored when either local pose is unsupported.
        amount = scale[:, 0] * (v['supported'][raw] & v['supported'][other])
        pose = v['pose']
        rot = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(198, 24, 3, 3)
        sample = slerp(rot[raw], rot[other], np.broadcast_to(amount[:, None], (len(raw), 24)))
        aa = Rotation.from_matrix(sample.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 24, 3)
        aa[amount == 0] = pose[raw[amount == 0]]
        offset = v['offset'][raw] + amount[:, None] * (v['offset'][other] - v['offset'][raw])
        joint, rotation = network.rig.fk(torch.FloatTensor(aa), torch.FloatTensor(v['joints']))
        tau = torch.linspace(0, 1, 198)
        dynamic_time = tau[raw] + torch.FloatTensor(amount) * (tau[other] - tau[raw])
        self.joints = torch.FloatTensor(v['joints']).to(device)
        self.tables = dict(T=torch.FloatTensor(target), q=network.quat(target[:, :, :3, :3]),
                           xyz=joint, rot=rotation, offset=torch.FloatTensor(offset),
                           joint_q=network.quat(rotation.numpy()), times=dynamic_time)
        self.tables = {key: val.to(device) for key, val in self.tables.items()}
        side = np.arange(len(raw)) % 3 != 0
        self.stats = dict(noncentral_clamps=int(((lo == hi) & side).sum()),
                          active_neighbor_missing=int((live & ~both & side[:, None]).sum()),
                          articulated_samples=int((amount > 0).sum()),
                          rigid_samples=int((scale[:, 1:] > 0).sum()))

    def at(self, model, raw, camera):
        if not (0 <= raw < 198 and 0 <= camera < 3):
            raise IndexError((raw, camera))
        k = raw * 3 + camera
        slot = {key: val[k:k+1] for key, val in self.tables.items()}
        p = model.person
        # Evaluate forward kinematics before LBS, then the original learned field.
        skin = network.rig.lbs(p.rest, p.weights, self.joints,
                               slot['xyz'], slot['rot']) + slot['offset'][:, None]
        blend = (p.weights @ slot['rot'].reshape(1, 24, 9)).reshape(1, -1, 3, 3)
        person = PosedWalker(p, skin=skin, blend=blend, times=slot['times'], joint_q=slot['joint_q'])
        return PosedBank(model, T=slot['T'], q=slot['q'], available=model.available[raw:raw+1],
                         person=person)

    def render(self, model, cam, *, editing=False, need_gradient=False):
        height, width = cam['valid'].shape
        k = cam['K']
        v, proj, center = capture.matrix(cam['view'], k, width, height, .2, 200.)
        bank = self.at(model, cam['raw'], cam['cam'])
        (x, rgb, scales, opacity, orientation), enabled = bank.state(0, center, delete=editing)
        depth = x @ v[:3, 2] + v[3, 2]
        subject = torch.arange(len(x), device=x.device) >= len(model.initial)
        features = torch.stack((depth, torch.ones_like(depth), subject.to(depth.dtype)), 1)
        screen = torch.zeros_like(x, requires_grad=need_gradient)
        _, image, aux, radii = capture.raster(x, screen, rgb, features, opacity, scales, orientation,
            enabled & (depth > .25), v, proj, center, width, height, k[0, 0], k[1, 1], 0)
        y, u = torch.meshgrid(torch.arange(height, device=x.device),
                              torch.arange(width, device=x.device), indexing='ij')
        rays = torch.stack(((u-k[0, 2])/k[0, 0], (y-k[1, 2])/k[1, 1], torch.ones_like(y)), 2)
        d = F.normalize(rays @ cam['view'][:3, :3], dim=-1)
        grid = torch.stack((torch.atan2(d[..., 1], d[..., 0])/torch.pi, d[..., 2]), -1)
        sky = F.grid_sample(model.sky, grid[None], align_corners=False, padding_mode='border')[0].sigmoid()
        return (image+(1-aux[1])*sky, aux[0]/aux[1].clamp_min(.01), aux[2], aux[1]), screen, radii


def camera_checks(times):
    sys.path.insert(0, str(BASE.parent/'ego692_e2e_20261220'))
    import lidar692
    origin = np.load(BASE/'motion.npz')['origin']
    max_k = max_view = max_matrix = 0.
    directions = set()
    held = total = 0
    for raw, frame in lidar692.records(BASE/'data/source.tfrecord', range(198)):
        cams = {c.name: c for c in frame.context.camera_calibrations}
        images = {i.name: i for i in frame.images}
        split = 'holdout' if raw % 5 == 4 else 'train'
        for root, w, h in [(BASE, 480, 320), (BASE/'hires', 960, 640)]:
            with np.load(root/'prepared'/split/f'{raw:03}.npz') as z:
                K, V = z['K'], z['view']
            for i in range(3):
                a = capture.calibration(cams[i+1], images[i+1], w, h)
                directions.add(a['direction'])
                assert a['t'] == times[raw, i]
                local = a['c2w'].copy()
                local[:3, 3] -= origin
                max_k = max(max_k, float(np.abs(a['K']-K[i]).max()))
                max_view = max(max_view, float(np.abs(np.linalg.inv(local)-V[i]).max()))
                view, intr = torch.FloatTensor(V[i]), torch.FloatTensor(K[i])
                old = views.project(dict(K=intr, view=view, valid=torch.empty(1).expand(h, w)))
                new = capture.matrix(view, intr, w, h, .2, 200.)
                max_matrix = max(max_matrix, *[float((x-y).abs().max()) for x, y in zip(old, new)])
                total += 1
                if split == 'holdout':
                    try:
                        views.view(raw, i, low=w == 480, device='cpu')
                    except ValueError as problem:
                        assert 'Held-out' in str(problem)
                        held += 1
                    else:
                        raise ValueError('Holdout in training sampler')
    draws = [training.draw(s) for s in range(35001, 40001)]
    assert set(draws) == {(r, i) for r in range(198) if r % 5 != 4 for i in range(3)}
    assert total == 1188 and held == 234
    assert max_k < 1e-9 and max_view < 1e-8 and max_matrix < 1.e-5
    return dict(views_per_resolution=594, canvases=[[480,320],[960,640]], packet_views=total,
                train=159, holdout=39, rejected_training_reads=held, audited_draws=len(draws),
                max_k_error=max_k, max_local_pose_error=max_view, max_matrix_error=max_matrix,
                max_clock_offset_ms=(1000*np.abs(times-times[:, :1]).max(axis=0)).tolist(),
                rolling_directions=sorted(directions))


def model_checks(exposure):
    model = network.Bank()
    full = torch.load(training.SOURCE, map_location='cpu', weights_only=False)
    assert full['step'] == 35000
    model.load_state_dict(full['model'], strict=True)
    del full
    kinds = training.read(BASE/'motion.json')['actors']
    vehicles = torch.tensor([v['kind'] == 1 for v in kinds])[model.index]
    rigid, body = len(model.index), len(model.person.rest)
    anchor_max = 0.
    with torch.no_grad():
        for raw in range(198):
            frame = exposure.at(model, raw, 0)
            assert torch.equal(frame.available[0], model.available[raw])
            for left, right in [(model, frame), (model.person, frame.person)]:
                keys = ('T', 'q') if left is model else ('skin', 'blend', 'times', 'joint_q')
                for k in keys:
                    anchor_max = max(anchor_max, float((getattr(left, k)[raw]-getattr(right, k)[0]).abs().max()))
        assert anchor_max < 1.e-6
        rows = []
        for r in (70, 80, 90, 96, 125):
            for i in range(3):
                cam = views.view(r, i, low=(r == 70), device='cpu')
                center = views.project(cam)[2]
                base, mask = model.state(r, center)
                state = exposure.at(model, r, i)
                current, enabled = state.state(0, center)
                assert torch.equal(mask, enabled) and all(torch.isfinite(x).all() for x in current)
                d = (current[0]-base[0]).norm(dim=1)
                assert d[:model.n].max() == 0.
                if i == 0:
                    anchor_max = max(anchor_max, *[float((a-b).abs().max()) for a,b in zip(current,base)])
                alive = enabled[model.n:model.n+rigid] & vehicles
                change = d[model.n:model.n+rigid][alive]
                rows.append(dict(raw=r, camera=i, vehicle_points=int(alive.sum()),
                    max_vehicle_delta_m=float(change.max()) if len(change) else None,
                    mean_person_delta_m=float(d[-body:].mean())))
                if r == 125:
                    deleted, m = state.state(0, center, delete=True)
                    assert torch.equal(m, enabled[:-body])
                    for x, y in zip(current, deleted):
                        assert torch.equal(x[:-body], y)
                del base, current
        assert anchor_max < 1.e-6
        assert max(x['max_vehicle_delta_m'] or 0 for x in rows) > .001
        assert max(x['mean_person_delta_m'] for x in rows) > .001
    # Exercise the existing deformable field and rigid-bank autograd path, no optimizer update.
    frame = exposure.at(model, 80, 1)
    pred, live = frame.state(0, torch.zeros(3))
    val = pred[0][-body:].square().mean() + pred[0][model.n:-body][vehicles & live[model.n:-body]].square().mean()
    params = (model.delta, model.person.canonical, *model.person.field.parameters())
    grads = torch.autograd.grad(val, params)
    assert all(torch.isfinite(g).all() for g in grads) and all(g.abs().sum() > 0 for g in grads[:2])
    assert sum(float(g.abs().sum()) for g in grads[2:]) > 0
    return dict(checkpoint_step=35000, strict=True, static=model.n, rigid=rigid, walker=body,
                front_pose_frames=198, front_max_abs=anchor_max, state_tests=rows,
                delete_tests=3, grad_tensors=len(grads), **exposure.stats)


def fingerprint(files, times):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode() + times.tobytes()).hexdigest()


def audit():
    files = identity()
    times = clock()
    print('Validated 35K, model inputs and prepared banks', flush=True)
    cameras = camera_checks(times)
    print(cameras, flush=True)
    actor = model_checks(Exposure(times))
    assert files['capture'] == training.digest(Path(capture.__file__))
    assert files['adapter'] == training.digest(Path(__file__))
    result = dict(files=files, binding=fingerprint(files, times), cameras=cameras, state=actor,
        device='cpu', gpu_calls=0, updates=0, verified=True,
        scope='692 native packets with archived ego readout correction. Per-camera exposure poses '
              'and times drive rigid actors, root and 24-joint local pose interpolation. '
              'No additional intra-readout object correction. GPU rasterization untested.')
    DEST.mkdir(parents=True, exist_ok=True)
    training.write(RECEIPT, result)
    print('CPU passed', result['binding'])


@contextlib.contextmanager
def bind(renderer, output):
    # The isolated CLI reuses the original training loop and evaluators in-process.
    prior = training.render, views.render, training.OUTPUT
    training.render, views.render, training.OUTPUT = renderer, renderer, output
    try:
        yield
    finally:
        training.render, views.render, training.OUTPUT = prior


def execute(stage):
    receipt = training.read(RECEIPT)
    times = clock()
    key = fingerprint(identity(), times)
    assert receipt['verified'] and receipt['binding'] == key
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    output = DEST/'gpu692'/key
    output.mkdir(exist_ok=True, parents=True)
    with (ROOT/'scene065_cut_20261219/fullq/.gpu_slot.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with bind(Exposure(times, 'cuda').render, output):
            if stage == 'smoke':
                training.smoke(key)
            else:
                passed = training.read(output/'passed.json')
                assert passed['binding'] == key and passed['seconds'] >= 600
                training.formal(stage, key)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('This adapter requires assertions')
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['audit', 'smoke', *training.GROUPS])
    args = p.parse_args()
    torch.set_num_threads(1)
    views.cv2.setNumThreads(1)
    if args.stage == 'audit':
        audit()
    else:
        execute(args.stage)

