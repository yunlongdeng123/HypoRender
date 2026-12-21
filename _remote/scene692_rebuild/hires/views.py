"""Paired 692 camera observations, differentiable projection and scoring at native half scale."""
from pathlib import Path
from functools import lru_cache
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from initialize import FOUR, CLIP, CROSS, VALID
from network import matrices
from train import write

SETS = {'four': FOUR, 'clip': CLIP, 'handoff': CROSS, 'validation': VALID,
        'boundary': [115, 120, 123, 124, 125, 126, 127, 129, 130]}


@lru_cache(maxsize=4)
def packet_arrays(root, raw):
    folder = 'holdout' if raw % 5 == 4 else 'train'
    with np.load(root / 'prepared' / folder / f'{raw:03}.npz') as z:
        return {name: z[name] for name in z.files}


def view(raw, camera, *, low=False, evaluation=False, device='cuda'):
    if not (0 <= raw < 198 and 0 <= camera < 3):
        raise ValueError('Invalid camera or time')
    if not evaluation and raw % 5 == 4:
        raise ValueError('Held-out training sample')
    arrays = packet_arrays(HERE.parent if low else HERE, raw)
    data = {name: torch.as_tensor(v[camera], device=device) for name, v in arrays.items()}
    data['rgb'] = data['rgb'].permute(2, 0, 1).float() / 255
    for name in ['view', 'K']:
        data[name] = data[name].float()
    for name in ['valid', 'mask', 'guard', 'ignore']:
        data[name] = data[name].bool()
    return dict(data, raw=raw, cam=camera)


def project(cam):
    height, width = cam['valid'].shape
    # The original camera matrix builder operates in 480 x 320 pixel centres.
    scale = cam['K'].new_tensor([480 / width, 320 / height])
    normalized = cam['K'].clone()
    normalized[:2, :2] *= scale[:, None]
    normalized[:2, 2] = (normalized[:2, 2] + .5) * scale - .5
    return matrices(cam['view'], normalized)


def render(model, cam, *, editing=False, need_gradient=False):
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    height, width = cam['valid'].shape
    k = cam['K']
    v, p, center = project(cam)
    (x, rgb, scales, opacity, orientation), enabled = model.state(cam['raw'], center, delete=editing)
    depth = x @ v[:3, 2] + v[3, 2]
    person = torch.arange(len(x), device=x.device) >= len(model.initial)
    extra = torch.stack((depth, torch.ones_like(depth), person.to(depth.dtype)), 1)
    settings = GaussianRasterizationSettings(
        image_height=height, image_width=width, tanfovx=width/(2*float(k[0, 0])),
        tanfovy=height/(2*float(k[1, 1])), bg=x.new_zeros(3), scale_modifier=1.,
        viewmatrix=v, projmatrix=p, sh_degree=0, campos=center, prefiltered=False, debug=False)
    screen = torch.zeros_like(x, requires_grad=need_gradient)
    _, image, aux, radii = GaussianRasterizer(raster_settings=settings)(
        means3D=x.contiguous(), means2D=screen, colors_precomp=rgb.contiguous(),
        features=extra.contiguous(), opacities=opacity.contiguous(), scales=scales.contiguous(),
        rotations=orientation.contiguous(), mask=enabled & (depth > .25))
    y, u = torch.meshgrid(torch.arange(height, device=x.device),
                          torch.arange(width, device=x.device), indexing='ij')
    rays = torch.stack(((u-k[0, 2])/k[0, 0], (y-k[1, 2])/k[1, 1], torch.ones_like(y)), 2)
    d = F.normalize(rays @ cam['view'][:3, :3], dim=-1)
    grid = torch.stack((torch.atan2(d[..., 1], d[..., 0])/torch.pi, d[..., 2]), -1)
    sky = F.grid_sample(model.sky, grid[None], align_corners=False, padding_mode='border')[0].sigmoid()
    return (image+(1-aux[1])*sky, aux[0]/aux[1].clamp_min(.01), aux[2], aux[1]), screen, radii


def similarity(target, pred, valid):
    # Luminance SSIM on windows wholly supported by valid pixels.
    def luma(rgb):
        return ((rgb[0]*.299 + rgb[1]*.587 + rgb[2]*.114).cpu().numpy()).astype('float32')
    def avg(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)
    a, b = luma(target), luma(pred)
    ma, mb = avg(a), avg(b)
    numerator = (2*ma*mb + .01**2) * (2*(avg(a*b) - ma*mb) + .03**2)
    denom = (ma*ma + mb*mb + .01**2) * (avg(a*a) + avg(b*b) - ma*ma - mb*mb + .03**2)
    ok = cv2.erode(valid.cpu().numpy().astype('uint8'), np.ones((11, 11), np.uint8)) > 0
    return float((numerator / denom)[ok].mean())


def psnr(rgb, target, keep):
    return float(-10*((rgb-target)[:, keep].square().mean().clamp_min(1e-10)).log10())


@torch.no_grad()
def evaluate(model, folder, label, *, images=True):
    from train import digest
    rows = []
    for raw in SETS[label]:
        for camera in range(3):
            data = view(raw, camera, evaluation=True)
            (image, depth, mass, alpha), _, _ = render(model, data)
            assert torch.isfinite(torch.stack([*image, depth, mass, alpha])).all()
            valid, target = data['valid'], data['rgb']
            mask = valid & data['mask']
            guard = data['guard']
            total = float(mass.sum())
            outside = float(mass[~guard].sum())
            delta = (image-target).abs().mean(0)
            row = dict(raw=raw, camera=camera, split='val' if raw % 5 == 4 else 'train',
                       supported=raw in model.person.supported, pixels=int(mask.sum()),
                       mask_pixels=int(mask.sum()), guard_pixels=int((valid & guard).sum()),
                       target_mass=total, mass_off_guard=outside, valid_mass_off_guard=float(mass[valid & ~guard].sum()),
                       spill=outside/max(total, .01), mae=float(delta[valid].mean()),
                       upper_psnr=psnr(image[:, :320], target[:, :320], valid[:320]),
                       psnr=psnr(image, target, valid), ssim=similarity(target, image, valid))
            output_image = images and label in ('four', 'handoff')
            if row['pixels'] or output_image:
                (hidden, _, residual, _), _, _ = render(model, data, editing=True)
                assert float(residual.abs().max()) == 0
                if row['pixels']:
                    restored = render(model, data)[0][0]
                    row.update(person_mae=float(delta[mask].mean()), visible=float(mass[mask].mean()),
                               mean_visible=float(mass[mask].mean()),
                               restore_max=float((restored-image).abs().max()),
                               delete_change=float((hidden-image).abs()[:, mask].mean()))
                    assert row['restore_max'] <= 1e-5
                if output_image:
                    combined = torch.cat([target, image, hidden], 2).clamp(0, 1).permute(1, 2, 0)
                    name = f'{label}_{raw:03d}_{camera}.png'
                    array = (combined.cpu().numpy()*255).round().astype('uint8')[:, :, ::-1]
                    assert cv2.imwrite(str(folder/name), array)
                    assert np.array_equal(cv2.imread(str(folder/name)), array)
                    row.update(comparison=name, sha256=digest(folder/name))
            rows.append(row)
    write(folder / (label+'.json'), rows)
    return rows
