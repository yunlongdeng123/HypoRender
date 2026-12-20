"""SparseDrive-S, nuScenes stage 2. Only the shared policy inputs are accepted."""
import hashlib
from pathlib import Path
import subprocess, sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent.parent/'scene065_cut_20261219/trackerlab/sparsedrive'
MODEL_SRC = SHARED/'src'
LAUNCHER = ROOT.parent/'stp3/vendor'
CHECKPOINT = Path('/cloud/cloud-s3fs/HypoRender-065-20261219/models/streetworld/sparsedrive/stage2.pth')
CHECKPOINT_SHA = 'a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad'
ORIGIN_XY = (0.943713, 0.)
PINS = {
    ROOT/'model_runtime.py': '6a59a262eec01b70f7c3d3bb403ca7bd125ea8b385faa96630d0f787ffe8e321',
    LAUNCHER/'policy_launcher/sparsedrive/native_agent.py': '4406814fd8f8be943dd2d0e509a0d9cc28f93b8e8a2a7ca14dae6ed1f2e1d241',
    LAUNCHER/'policy_launcher/sparsedrive/dataparser.py': 'fb027e9afa2f0c6f5925cf58c42df4df60a908002523da8dee5fc788ca3e871d',
    LAUNCHER/'policy_launcher/common/trajectory.py': '93e3b291a595bd6fda1f2a865a9f8d5f2ec69e2464bcc4ad324d7bd64f30ab0b'
}


def check_sources():
    for code, digest in PINS.items():
        if hashlib.sha256(code.read_bytes()).hexdigest()!=digest:
            raise ValueError('unexpected source revision '+str(code))


def convert_info(info):
    # WOD uses Unix seconds, but launcher stores current_timestamp in a float32.
    # A relative clock preserves 0.5 s increments required by the instance banks.
    rel=float(info['relative_timestamp'])
    if not np.isfinite(rel) or not 0<=rel<60:
        raise ValueError('expected scene-relative clock in seconds')
    return dict(info, current_timestamp=rel, accelerate=info['linear_acceleration'])


class Policy:
    def __init__(self, native):
        self.native=native
        self.reset()

    def reset(self):
        self.native.reset()
        self.previous=None

    def predict_action(self, obs_img, obs_info):
        state=convert_info(obs_info)
        ident=state['scene_token']
        t=np.float32(state['current_timestamp'])
        if self.previous is not None and self.previous[0]==ident and self.previous[1]>=t:
            raise ValueError('non-increasing instance-bank clock')
        plan=self.native.predict_action(obs_img, state)
        self.previous=(ident,t)
        return plan


def build(device='cuda'):
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(ROOT),str(MODEL_SRC),str(LAUNCHER)]
    check_sources()
    mount=subprocess.check_output(['findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs'],text=True).strip()
    if mount!='fuse.s3fs' or (ROOT/'stage2.pth').resolve()!=CHECKPOINT:
        raise ValueError('expected cloud checkpoint')
    import model_runtime as runtime
    from policy_launcher.sparsedrive.native_agent import SparseDriveNativeAgent, FIXED_LIDAR_TOP_TO_EGO
    if runtime.WEIGHTS_SHA!=CHECKPOINT_SHA or not np.allclose(FIXED_LIDAR_TOP_TO_EGO[:2,3],ORIGIN_XY):
        raise ValueError('checkpoint or LiDAR reference differs')
    if not __debug__:
        raise RuntimeError('runtime verification requires Python without -O')
    runtime.SRC=MODEL_SRC
    runtime.V=ROOT
    model,count=runtime.build(str(device))
    model.requires_grad_(False)
    return Policy(SparseDriveNativeAgent(model))
