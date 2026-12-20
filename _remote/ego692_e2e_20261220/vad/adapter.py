"""Waymo sensor packets -> StreetWorld VAD-Base policy, ego coordinates in meters."""
import contextlib
import hashlib
import inspect
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
WEIGHT = VENDOR / 'VAD/ckpts/VAD_base.pth'
ENV = Path((HERE / "python.txt").read_text().strip()).parents[2]
ORIGIN_XY = (0.943713, 0.0)
WEIGHT_SHA = '4086547b921fee23139b09f0b79fd53a8b66dd02dd791ea80454d8237cefe4c4'
PIN = 'fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95'
UPSTREAM = '1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def prepare():
    """Keep the shared venv and both source trees pristine."""
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(VENDOR), str(VENDOR / "VAD"), str(ENV / "mmdetection3d-1.0.0rc6")]
    os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / 'numba'))
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / 'mpl'))
    import torch
    from policy_launcher.vad import loader
    from mmcv.ops import points_in_boxes_part
    # MMCV moved this dataset utility after mmdet3d 0.17.
    roi = types.ModuleType('mmdet3d.ops.roiaware_pool3d')
    roi.points_in_boxes_gpu = points_in_boxes_part
    sys.modules.setdefault(roi.__name__, roi)
    from policy_launcher.uniad.dataparser import LIDAR_TO_EGO_4X4
    from policy_launcher.vad import native_agent
    np.testing.assert_allclose(LIDAR_TO_EGO_4X4[:2, 3], ORIGIN_XY, atol=1e-7)
    return torch, loader, native_agent


def parser(device):
    from policy_launcher.vad import dataparser as data
    from policy_launcher.uniad.dataparser import build_image_input
    if str(device) != 'cpu':
        return data.parse_vad_obs
    # Unmodified preprocessing, omit just the unconditional CUDA allocation.
    src = inspect.getsource(build_image_input)
    assert src.count(".cuda()") == 1
    namespace = dict(build_image_input.__globals__)
    exec(compile(src.replace(".cuda()", ""), "<vad-cpu-parser>", "exec"), namespace)
    def parse(images, info):
        with patch.object(data, 'build_image_input', namespace['build_image_input']):
            return data.parse_vad_obs(images, info)
    return parse


def attention_cpu(value, shape, locations, weights):
    """Lay out K/V once per layer. MMCV otherwise re-copies all K/V per tile."""
    import torch
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch as kernel
    # Keep complete spatial levels in the final physical dimension so
    # MMCV's per-level [B*heads, channels, H, W] reshape is a view.
    value = value.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    return torch.cat([kernel(value, shape, loc, w) for loc, w in zip(
        locations.split(384, dim=1), weights.split(384, dim=1))], dim=1)


def cpu_tiling(model):
    """Bound memory in CPU-only dry runs. No spatial or temporal downsampling."""
    import torch
    from projects.mmdet3d_plugin.VAD.modules import decoder, spatial_cross_attention, temporal_self_attention
    for module in (decoder, spatial_cross_attention, temporal_self_attention):
        module.multi_scale_deformable_attn_pytorch = attention_cpu
    # Encoder and FPN run independently per camera in evaluation mode.
    original = model.extract_feat
    def cameras(img, img_metas=None, len_queue=None):
        assert not model.training and len_queue is None and img.shape[:2] == (1, 6)
        groups = [original(img[:, i:i+2], img_metas) for i in range(0, 6, 2)]
        return [torch.cat(features, dim=1) for features in zip(*groups)]
    model.extract_feat = cameras


def build(device='cuda'):
    if sha(WEIGHT) != WEIGHT_SHA:
        raise ValueError('Unexpected VAD-Base checkpoint')
    torch, loader, native = prepare()
    if str(device) != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('VAD GPU inference needs a visible GPU')
    cfg = dict(config_path=str(VENDOR / 'VAD/projects/configs/VAD/VAD_base_stage_2.py'),
               checkpoint_path=str(WEIGHT), AD_root=str(VENDOR / 'VAD'), device=device)
    audit = dict(checkpoint_sha256=WEIGHT_SHA, policy_launcher=PIN, vad=UPSTREAM,
                 color='RGB (StreetWorld direct)', image_scale=0.8, cpu_tiling=str(device) == 'cpu')
    def strict_load(model, path, map_location):
        # Stage 2 includes Adam and metadata. Page only model weights into RAM.
        checkpoint = torch.load(path, map_location=map_location, mmap=True)
        state = checkpoint['state_dict']
        model.load_state_dict(state, strict=True)
        if not all(torch.isfinite(v).all().item() for v in model.state_dict().values()):
            raise ValueError('Non-finite model weights')
        audit.update(strict_keys=len(state), finite=True,
                     state_bytes=sum(v.numel()*v.element_size() for v in state.values()))
        return {'meta': checkpoint['meta']}
    with patch.object(loader, 'load_checkpoint', strict_load), contextlib.redirect_stdout(sys.stderr):
        model = loader.create_vad(cfg)
    if str(device) == 'cpu':
        cpu_tiling(model)
    parse = parser(device)

    class Policy:
        def predict_action(self, obs_img, obs_info):
            # Keep the StreetWorld color convention, camera order and raw origin.
            data = native.to_device(parse(obs_img, obs_info), device)
            with torch.no_grad():
                out = model(return_loss=False, rescale=True, **data)
            xy = native._decode_traj_from_pts_bbox(out[0]['pts_bbox'])
            if xy.shape != (6, 2) or not np.isfinite(xy).all():
                raise ValueError('Invalid VAD output')
            return xy
    policy = Policy()
    policy.audit = audit
    return policy
