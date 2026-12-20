"""Waymo sensors -> pinned StreetWorld UniAD parser -> UniAD_SIM -> FL trajectory."""
import contextlib
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'UniAD_SIM'
WEIGHT = ROOT / 'ckpts/uniad_base_e2e.pth'
SHA = '0ad0c2f5dc9788a41c313305779ea49346aeb742d1f6bb5ad25c46f9beffc990'
ORIGIN_XY = (0.943713, 0.)
PINS = {
    'policy_launcher/uniad/dataparser.py': 'c736349aa724e477f202d1730e8c404cd54b5c8de19153d6df77c21a4ed1f0ab',
    'policy_launcher/uniad/loader.py': '5682f33e72e898d3ebd991948aa37a2a7637a817a3bce634320e5244bcd3fdd2',
    'policy_launcher/uniad/native_agent.py': 'cedcd2de0d30e288097c7cf2617cbe9ec0f50b3fcba3826d2ff5b9810e9f9339',
    'UniAD_SIM/projects/mmdet3d_plugin/uniad/detectors/uniad_e2e.py': 'e037a95c8e4e27a1ac20b04e120b5615f9b196ca088cab8eac2446b1d0fe865b',
    'UniAD_SIM/projects/mmdet3d_plugin/uniad/detectors/uniad_track.py': '514eae2645e44625097b02c9c13353a30f5ec1d234983e990cffc5b6a648f23b',
    'UniAD_SIM/projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py': 'dfe18db4cd8c89808f22d3bfc3db4d2dd544c465bfb8d71b10c489459041b459',
    'UniAD_SIM/projects/configs/stage2_e2e/base_e2e.py': 'da05b3fe7d929fbd7e48dd85dbda9fa2278181a52cfbe411b60e570bae2b9d2c',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def bootstrap():
    sys.dont_write_bytecode = True
    dep = Path((HERE / 'python.txt').read_text().strip()).parents[2] / 'mmdetection3d-1.0.0rc6'
    sys.path[:0] = [str(HERE), str(dep)]
    tmp = HERE / 'tmp'
    tmp.mkdir(exist_ok=True)
    for k, d in [('TMPDIR', ''), ('NUMBA_CACHE_DIR', 'numba'), ('XDG_CACHE_HOME', 'cache'), ('MPLCONFIGDIR', 'mpl')]:
        os.environ[k] = str(tmp / d)
    for n, v in [('float', float), ('int', int), ('bool', bool), ('complex', complex), ('object', object)]:
        if n not in np.__dict__:
            setattr(np, n, v)
    for path, expected in PINS.items():
        if digest(HERE / path) != expected:
            raise RuntimeError('source digest: ' + path)


def parse(images, info, device):
    from policy_launcher.uniad.dataparser import parse_uniad_obs
    if device == 'cpu':
        # Local compile of the pinned parser for CPU validation only. Never patch torch.
        if not hasattr(parse, '_cpu'):
            p = HERE / 'policy_launcher/uniad/dataparser.py'
            source = p.read_text()
            assert source.count('.cuda()') == 1
            g = {}
            exec(compile(source.replace('.cuda()', '.cpu()'), str(p), 'exec'), g)
            parse._cpu = g['parse_uniad_obs']
        raw = parse._cpu(images, info)
    else:
        raw = parse_uniad_obs(images, info)
    # UniAD_SIM expects an image tensor and a scalar timestamp, not lists.
    raw['img'] = raw['img'][0]
    raw['timestamp'] = float(info['relative_timestamp'])
    raw['l2g_t'] = raw['l2g_t'][0]
    raw['l2g_r_mat'] = raw['l2g_r_mat'][0]
    if tuple(raw['img'].shape) != (1, 6, 3, 900, 1600):
        raise ValueError('expected six 1600 x 900 RGB slots')
    return raw


def trajectory(points):
    from policy_launcher.common.trajectory import lidar_to_ego_front_left
    from policy_launcher.uniad.dataparser import LIDAR_TO_EGO_4X4
    result = lidar_to_ego_front_left(points, LIDAR_TO_EGO_4X4)
    if result.shape != (6, 2) or not np.isfinite(result).all():
        raise ValueError('invalid plan')
    return result


class Agent:
    def __init__(self, model, device, pose_fix=True):
        self.model, self.device, self.pose_fix = model, device, pose_fix
        self.reset()
        # The detector computes its own CAN delta. Check the actual BEV input.
        original = self.model.module.get_bevs

        def checked(img, metas, **kwargs):
            delta = np.asarray(metas[0]['can_bus'])[[0, 1, 2, -1]]
            self.pose_error = float(np.max(np.abs(delta - self.expected)))
            history = kwargs.get('prev_bev') is not None
            if history != (self.last is not None):
                raise RuntimeError('unexpected temporal state')
            if self.pose_fix and not self.pose_error <= 1e-4:
                raise RuntimeError('inconsistent BEV motion')
            return original(img, metas, **kwargs)

        self.model.module.get_bevs = checked

    def reset(self):
        m = self.model.module
        m.prev_bev, m.test_track_instances = None, None
        m.prev_frame_info.update(prev_bev=None, scene_token=None, prev_pos=0, prev_angle=0)
        m.track_base.clear()
        self.token, self.last, self.previous = None, None, None

    def predict_action(self, obs_img, obs_info):
        import torch
        if self.token != obs_info['scene_token']:
            self.reset()
            self.token = obs_info['scene_token']
        if self.last is not None and obs_info['relative_timestamp'] <= self.last:
            raise ValueError('timestamps must increase within an episode')
        data = parse(obs_img, obs_info, self.device)
        current = np.r_[obs_info['ego_pos'], math.degrees(obs_info['ego_rot'][2])]
        self.expected = np.zeros(4) if self.previous is None else current - self.previous
        self.expected[-1] = (self.expected[-1] + 180.) % 360. - 180.
        if self.pose_fix:
            # The public tracker writes prev_bev to a field separate from CAN history.
            m = self.model.module
            m.prev_frame_info['prev_bev'] = m.prev_bev
            can = data['img_metas'][0][0]['can_bus']
            if self.previous is not None:
                can[-1] = m.prev_frame_info['prev_angle'] + self.expected[-1]
        self.pose_error = None
        with torch.no_grad():
            # The public UniAD_SIM forward_test does not accept feature_extractor.
            result = self.model(return_loss=False, rescale=True, **data)[0]
        if self.pose_error is None:
            raise RuntimeError('missing BEV check')
        plan = result['planning']['result_planning']['sdc_traj'][0]
        out = trajectory(plan.detach().cpu().numpy())
        self.last, self.previous = data['timestamp'], current
        return out


def build(device='cuda', pose_fix=True):
    bootstrap()
    import torch
    if device not in ('cuda', 'cuda:0', 'cpu'):
        raise ValueError('use CUDA_VISIBLE_DEVICES to expose one device')
    if (device == 'cpu') == torch.cuda.is_available():
        raise RuntimeError('CPU preflight requires CUDA_VISIBLE_DEVICES empty. GPU run needs device 0.')
    if digest(WEIGHT) != SHA:
        raise RuntimeError('checkpoint digest')
    from policy_launcher.uniad import loader
    from policy_launcher.uniad.native_agent import UniADNativeAgent
    from policy_launcher.uniad.dataparser import LIDAR_TO_EGO_4X4
    np.testing.assert_allclose(LIDAR_TO_EGO_4X4[:2, 3], ORIGIN_XY, atol=1e-7)
    load = loader.load_checkpoint
    copied = {}

    def verify(model, path, map_location):
        checkpoint = load(model, path, map_location=map_location)
        current, state = model.state_dict(), checkpoint['state_dict']
        if current.keys() != state.keys() or len(state) != 2457:
            raise RuntimeError('model and checkpoint keys differ')
        for k, v in current.items():
            if not torch.equal(v.cpu(), state[k]) or not torch.isfinite(v).all():
                raise RuntimeError('checkpoint tensor ' + k)
        copied['tensors'] = len(state)
        return checkpoint

    wd = Path.cwd()
    try:
        os.chdir(HERE)
        loader.load_checkpoint = verify
        with contextlib.redirect_stdout(sys.stderr):
            native = UniADNativeAgent(device)
    finally:
        os.chdir(wd)
        loader.load_checkpoint = load
    if native.model_device.type != device.split(':')[0]:
        raise RuntimeError('wrong model device')
    if device == "cpu":
        cpu_chunks(native.uniad_model)
    agent = Agent(native.uniad_model, device, pose_fix)
    agent.tensors_verified = copied['tensors']
    return agent


def cpu_chunks(model):
    """Limit CPU scratch. Split independent camera views and independent queries only."""
    import torch
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch as kernel

    def split(value, shape, loc, attn):
        # Legacy Stage 2 seg head has four learned levels but one actual BEV
        # level (UniAD issue #108). Match MMCV 1.7.2 CUDA flat pointer strides
        # in ms_deform_attn_cuda.cu:237-268, before slicing query tiles.
        if len(shape) != loc.shape[3]:
            b, q, heads, levels, samples, xy = loc.shape
            if (b, len(shape), levels, xy) != (1, 1, 4, 2):
                raise ValueError('unsupported number of attention levels')
            n = q * heads * samples
            loc = loc.contiguous().view(-1)[:2*n].view(1,q,heads,1,samples,2)
            attn = attn.contiguous().view(-1)[:n].view(1,q,heads,1,samples)
        value = value.permute(0,2,3,1).contiguous().permute(0,3,1,2)
        step = 2048 // min(4, value.shape[0])
        return torch.cat([kernel(value, shape, loc[:, a:a+step], attn[:, a:a+step])
                          for a in range(0, loc.shape[1], step)], dim=1)

    for name, module in list(sys.modules.items()):
        if (name.startswith('projects.mmdet3d_plugin.') or name == 'mmcv.ops.multi_scale_deform_attn') and getattr(module, 'multi_scale_deformable_attn_pytorch', None) is kernel:
            module.multi_scale_deformable_attn_pytorch = split
    backbone = model.module.img_backbone
    assert not backbone.training
    forward = backbone.forward

    def serial(views):
        features = [forward(im) for im in views.split(1)]
        return tuple(torch.cat(parts, dim=0) for parts in zip(*features))
    backbone.forward = serial
