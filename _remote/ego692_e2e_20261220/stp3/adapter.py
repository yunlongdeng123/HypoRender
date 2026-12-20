"""ST-P3 deployment adapter. Keep StreetWorld's actor and output coordinate convention."""
from pathlib import Path
import hashlib
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / 'vendor'
CKPT = Path('/cloud/cloud-s3fs/HypoRender-065-20261219/models/streetworld/stp3/stp3_nuscenes.ckpt')
SHA = '62de2739211dd0d591d125440db7969488b2304ae58531594f60fa47f7e424bd'
ORIGIN_XY = (0.943713, 0.0)
RECEPTIVE_FIELD = 3
HORIZON_DT = 0.5


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


class _CheckpointMetadata:
    """Allow the Lightning callback class as a legacy dictionary key only."""


class _LegacyEncoderNumpy:
    """Local NumPy compatibility for OpenDriveLab/ST-P3 encoder's two np.int casts."""
    int = int

    def __getattr__(self, name):
        import numpy
        return getattr(numpy, name)


def _load_model(settings):
    import torch
    from stp3.models import encoder
    from stp3.models.stp3 import STP3
    from stp3.config import get_cfg
    from efficientnet_pytorch import EfficientNet

    # This avoids legacy trainer-only imports, e.g. the old Lightning metrics API.
    path = Path(settings['checkpoint_path']).resolve()
    fs = subprocess.check_output(['findmnt', '-no', 'FSTYPE', '-T', str(path)], text=True)
    if path != CKPT or fs.strip() != 'fuse.s3fs' or sha(path) != SHA:
        raise ValueError('ST-P3 checkpoint origin or digest mismatch')
    callback = 'pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint'
    with torch.serialization.safe_globals([(_CheckpointMetadata, callback)]):
        d = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    cfg = get_cfg(cfg_dict=d['hyper_parameters'])
    if (cfg.DATASET.NAME, cfg.PLANNING.ENABLED, cfg.TIME_RECEPTIVE_FIELD, cfg.N_FUTURE_FRAMES) != ('nuscenes', True, 3, 6):
        raise ValueError('unexpected data or planner settings')
    encoder.np = _LegacyEncoderNumpy()
    # Model state already contains every encoder weight. Avoid a second internet fetch.
    with patch.object(EfficientNet, 'from_pretrained', EfficientNet.from_name):
        model = STP3(cfg)
    # Registered by upstream stp3/trainer.py after STP3() construction.
    for name in ('segmentation','pedestrian','hdmap','depths','planning'):
        model.register_parameter(name+'_weight', torch.nn.Parameter(torch.tensor(0.)))
    state = d['state_dict']
    if {k for k in state if not k.startswith('model.')} != {'metric_planning_val.dx', 'metric_planning_val.bx'}:
        raise ValueError('unexpected non-model tensors')
    tensors = {k[6:]:v for k,v in state.items() if k.startswith('model.')}
    if any(not torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError('non-finite weight')
    model.load_state_dict(tensors, strict=True)
    model.checkpoint_meta = dict(sha256=SHA, bytes=path.stat().st_size,
        tensors=len(tensors), strict=True, finite=True, epoch=d['epoch'], global_step=d['global_step'])
    return model.eval().requires_grad_(False).to(settings['device'])


def build(device='cuda'):
    import numpy as np
    sys.path[:0] = [str(VENDOR/'ST-P3'), str(VENDOR)]
    from policy_launcher.stp3 import loader
    from policy_launcher.stp3.native_agent import STP3NativeAgent, LIDAR_TOP_TO_EGO
    if not np.allclose(LIDAR_TOP_TO_EGO[:2,3], ORIGIN_XY, atol=1e-7):
        raise ValueError('unexpected LiDAR anchor')
    with patch.object(loader, 'create_stp3', _load_model):
        return STP3NativeAgent(device)
