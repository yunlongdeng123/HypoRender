"""Use only the pre-registered, occlusion-vetoed side-road support in the training split."""
import hashlib,io,json,functools
from pathlib import Path
import numpy as np
import torch
from road_rgb import static_road_term

SOURCE=Path('/root/HypoRender/_remote/s1_side_audit_20261225/records/road.json')
SEAL='3bee64d96d9bea80b0a2ae3e5acff6d2fba75964363cb73ab95b5b9d77b50ddb'

def checked(path,digest):
    d=path.read_bytes()
    if hashlib.sha256(d).hexdigest()!=digest:raise ValueError(path)
    return d
spec=json.loads(checked(SOURCE,SEAL))
checked(Path(__file__).with_name('road_rgb.py'),spec['model'])
sides=('CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
assert set(spec['masks'])=={f'{i:03d}_{c}.npy' for i in range(199) if i%5!=4 for c in sides}

@functools.lru_cache(maxsize=320)
def fetch(i,c):
    assert i%5!=4 and c in sides
    key=f'{i:03d}_{c}.npy'
    buf=checked(Path(spec['folder'])/key,spec['masks'][key])
    data=np.load(io.BytesIO(buf),allow_pickle=False)
    assert data.dtype==np.uint8 and data.size==19200
    mask=np.unpackbits(data).reshape(320,480).astype(bool)
    return torch.from_numpy(mask),int(mask.sum())

def add_road_gradient(p,cam,routed,stats):
    if not hasattr(cam,'_road_color_only'):
        mask,n=fetch(cam.raw,cam.camera_name)
        assert not (mask & cam.valid_pixels.detach().cpu().bool().reshape(320,480)).any()
        cam._road_color_only=(mask.to(device=p['render_s'].device),n,cam.raw,cam.camera_name)
    mask,n,i,c=cam._road_color_only
    assert (i,c)==(cam.raw,cam.camera_name)
    stats.update(road_added_pixels=n,road_added_l1=0.)
    if not n:return routed
    term=static_road_term(p,cam,mask)
    value=float(term.detach())
    assert term.requires_grad and 0<=value<float('inf')
    stats['road_added_l1']=value
    return routed+term
