"""Import and offline metric initialization audit. No renderer or GPU calls."""
import os
import sys
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
import socket
def audit(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("offline CPU test disallows network")
sys.addaudithook(audit)
import importlib
import importlib.metadata as meta
import traceback
import json
from pathlib import Path
import hashlib
root=Path(os.environ["OMNI_RUNTIME"])
import torch
base=['torchvision','nvdiffrast.torch','kornia','omegaconf','imageio','trimesh','sklearn','open3d','torchmetrics','pytorch_msssim','viser','nerfview','lpips','cv2']
full=['gpu_engine','render_queries','full_state','pytorch3d','pytorch3d.transforms','pytorch3d.ops','gsplat','gsplat.rendering','gsplat.cuda._wrapper','gsplat.cuda_legacy._wrapper','datasets.driving_dataset','datasets.waymo.waymo_sourceloader','models.gaussians.basics','models.nodes','models.modules','models.trainers.scene_graph','models.trainers.base','models.video_utils']
modules={'torch':torch.__file__}
if '--base' not in sys.argv:
    import bind_gsplat
    modules['gsplat_cuda']=str(bind_gsplat.binary)
    assert all(hasattr(bind_gsplat.mod,x) for x in ('fully_fused_projection_fwd','rasterize_to_pixels_fwd'))
    assert not torch.cuda.is_initialized()

errors={}
for p in base + (full if '--base' not in sys.argv else []):
    try:
        obj=importlib.import_module(p)
        modules[p]=obj.__file__
        print(p, obj.__file__)
    except Exception as e:
        errors[p]=repr(e)
        traceback.print_exc(limit=5)
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
lpips=LearnedPerceptualImagePatchSimilarity(normalize=True)
assert all(t.device.type=='cpu' for t in lpips.parameters())
assert not torch.cuda.is_initialized()
print('LPIPS offline CPU initialization, OK')
if errors:
    print(json.dumps(errors,indent=1))
    raise SystemExit(2)
versions={}
for package in ('torch','torchvision','numpy','nvdiffrast','torchmetrics','pytorch-msssim','viser','nerfview','kornia','omegaconf','msgpack','jaxtyping','typeguard','open3d','pytorch3d','gsplat','lpips','Pillow','iopath','fvcore'):
    try:
        versions[package]=meta.version(package)
    except meta.PackageNotFoundError:
        continue
if '--base' not in sys.argv:
    assert versions['gsplat']=='1.3.0' and versions['pytorch3d'].startswith('0.7.5'),versions
    assert Path(modules['models.trainers.base']).is_relative_to(Path(os.environ['OMNI_VENDOR']))
assert versions['torch']=='2.2.2+cu118'
data=dict(status='OK',python=sys.version,executable=sys.executable,cuda_initialized=torch.cuda.is_initialized(),offline_lpips_cpu=True,versions=versions,modules=modules,vendor=json.loads((root/'vendor/identity.json').read_text()),env_sha256=hashlib.sha256((root/'env.sh').read_bytes()).hexdigest())
if '--base' not in sys.argv:
    data['gsplat_cuda_sha256']=bind_gsplat.sha256
    data['binding_sha256']=hashlib.sha256(Path(bind_gsplat.__file__).read_bytes()).hexdigest()
    data['gpu_forward']=False
    data['gpu_memory_measured']=False
    data['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(root/('cpu_base.json' if '--base' in sys.argv else 'cpu_imports.json')).write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(versions,indent=2))
