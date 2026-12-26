"""A's bit-exact frozen physical layers. No live renderer or CUDA device is needed."""
from types import SimpleNamespace, ModuleType
import importlib.util
from pathlib import Path
import os, sys
import numpy as np
import torch
import capture as cap

W = Path('/root/autodl-tmp/_wsjob')
A = W/'s1_road_fov_20261225/road'
OLD = W/'s1_median_seam_20261226'
DST = W/'s1_surface_20261226/appearance/A'
PIN = '8f69fd748375f8bdd5a46ce7eb86cbf587988fc98c66e467ac0ded7973206be9'


def physical():
    """Use production physical camera data assembly and a CPU metadata container."""
    p = A/'runtime/base_code/front3_data.py'
    assert cap.sha(p) == '0ecdf4460ddac5d63483df7967e66bcafacb9d1540ad1b7d410fc4b285021d2d'
    spec = importlib.util.spec_from_file_location('appearance_front3', p)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    # This test runs in a CPU-only interpreter, isolated from production imports.
    assert 'scene.cameras' not in sys.modules
    cameras = ModuleType('scene.cameras')
    cameras.Camera = SimpleNamespace
    sys.modules['scene.cameras'] = cameras
    args = SimpleNamespace(front3_views=cap.VIEWS, front3_views_sha256=cap.VIEWS_SHA,
                           dynamic_actor_ids=cap.read(A/'runtime/config_C.json')['dynamic_actor_ids'])
    return lib.PhysicalViews(args,np.loadtxt(A/'runtime/inputs/transform_matrix.txt'),None)


class Frozen:
    args = SimpleNamespace(neg_fov=False)
    handoff = None

    def __init__(self):
        self.pv = physical()
        self.scene = self
        self.n = 0
        fp = OLD/'native/complete.json'
        assert cap.sha(fp) == 'cbabf9a035382c8322512c2ee919b24349b150b98e735c9cdcb6ef86da14d9c2'
        f = cap.read(fp)
        assert f['updates'] == 0 and f['checkpoint'] == PIN
        self.items = {(row['raw'],row['camera']):row for row in f['views']}
        assert len(self.items) == 597

    def get_physical(self,i,c):
        return self.pv.camera(i,c,supervision=False)

    def render(self,camera,aux=False):
        assert not aux
        key = camera.raw,camera.camera_name
        record = self.items[key]
        assert (record['replay'] is None) == (camera.raw in cap.TRAIN)
        path = OLD/'native/layers'/(record['name']+'.npz')
        assert cap.sha(path) == record['layers']
        with np.load(path,allow_pickle=False) as obj:
            raw = torch.from_numpy(obj['rgb']).permute(2,0,1)
            alpha = torch.from_numpy(obj['alpha'])[None]
            env = torch.from_numpy(obj['env']).permute(2,0,1)
        self.n += 1
        return dict(render=raw+(1.-alpha)*env, raw_rgb=raw, alpha=alpha, env_rgb=env)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(1)
    fp = A/'job/holdout/manifest.json'
    assert cap.sha(fp) == '58787ca89a98f9f9a76f8acf39cb7e4726e993adecb20d74c851622fe6292ed9'
    assert cap.read(fp)['checkpoint'] == PIN
    b = Frozen()
    spec = cap.run(b, PIN, fp.parent, DST, save_held=False)
    assert spec['raw_replay_max'] == 0 and b.n in (0,597)
    print('CPU replay', b.n, spec['projected_bytes'], flush=True)


if __name__ == '__main__':
    main()
