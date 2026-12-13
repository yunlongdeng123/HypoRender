"""Static residual transport. Geometry, actor coverage and poses are read-only.

No image from the former vehicle position is a colour donor. The source camera
provides only projected instance labels. Reprojection uses the measured road
height field, independently of possible floating blobs in the static model.
"""
from pathlib import Path
import sys
import numpy as np
import cv2
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from road_patch import _gray, _smooth, _intersections


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rgb8(rgb):
    return np.rint(np.clip(rgb, 0, 1)*255).astype('uint8')


def aligned_delta(prediction, primary):
    """Identical signed float BOX resampling to original C static_transport.py."""
    require(prediction.shape == primary.shape == (1024, 1536, 3), 'Unexpected model grid')
    delta = (prediction.astype('f') - primary)/255
    return np.stack([np.asarray(Image.fromarray(c).resize((480, 320), getattr(Image, 'Resampling', Image).BOX))
                     for c in delta.transpose(2, 0, 1)], axis=-1)


def visible_transfer(layers, residual):
    a, w = layers['static_alpha'], layers['static_visible']
    require(np.isfinite(residual).all() and (w >= 0).all() and (a >= 0).all()
            and (w-a).max() < 2e-4 and not ((a == 0) & (w > 0)).any(),
            'Inconsistent static visibility')
    fraction = np.divide(w, a, out=np.zeros_like(w), where=a > 0)
    # Exactly W/alpha, not a binary foreground stencil and not independent alpha.
    correction = fraction[..., None]*residual
    return layers['rgb_linear'] + correction, correction


def rays(geometry, road):
    h, w = geometry['owner'].shape
    y, x = np.indices((h, w))
    xy, d, u, v, ok = _intersections(geometry['K'], geometry['T_map_camera'],
                                      road, x.ravel(), y.ravel())
    return xy.reshape(h, w, 2), road_project(road, u, v, (h, w)), ok.reshape(h, w)


def road_project(road, u, v, shape):
    return cv2.remap(np.asarray(road['height'], 'f'), u.reshape(shape), v.reshape(shape),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def locate(xy, z, geometry):
    """Project target rays onto the anchor camera, preserving integer pixel centres."""
    pose = geometry['T_map_camera']
    camera = (np.dstack((xy, z))-pose[:3, 3]) @ pose[:3, :3]
    proj = camera @ geometry['K'].T
    uv = (proj[..., :2] / np.maximum(.001, proj[..., 2:])).astype('f')
    h, w = geometry['owner'].shape
    inside = ((proj[..., 2] > 0) & (uv[..., 0] >= 0) & (uv[..., 0] <= w-1) &
              (uv[..., 1] >= 0) & (uv[..., 1] <= h-1))
    return uv, inside


def safe_static(geometry, roster, xy, valid, max_dynamic=.01):
    owner = geometry['owner']
    dynamic = geometry['alpha'] - geometry['static_visible']
    blocked = (owner != 0) | (dynamic > max_dynamic)
    # Keep a one-pixel boundary around any visible dynamic object. Preserve
    # contact shadows below all active vehicle boxes, including the moved car.
    blocked = cv2.dilate(blocked.astype('uint8'), np.ones((3, 3), 'uint8')) != 0
    for name in ('a9', 'a20', 'a3'):
        if name not in roster:
            continue
        actor = roster[name]
        pose = np.asarray(actor['pose'])
        local = (xy-pose[:2, 3]) @ pose[:2, :2]
        blocked |= ((abs(local[..., 0]) < actor['dims'][0]*.5+.20) &
                    (abs(local[..., 1]) < actor['dims'][1]*.5+.23))
    return valid & ~blocked & (geometry['static_visible'] > .50)


def vacancy(source, geometry, roster, tags, road):
    """Use old actor geometry to localize newly exposed road, including rig motion."""
    xy, z, valid = rays(geometry, road)
    uv, inside = locate(xy, z, source)
    old_mask = np.isin(source['owner'], tags).astype('uint8')
    was_vehicle = cv2.remap(old_mask, uv, None, cv2.INTER_NEAREST).astype(bool)
    safe = safe_static(geometry, roster, xy, valid & inside)
    return safe & was_vehicle, safe


def fit_window(core, safe, native, proposal):
    """Bound spillover into asphalt beside the former footprint.

    An adjoining dark band can be old contact shadow. Extend only if the
    proposal lifts the dark band and is connected to the vacated region.
    Reject conspicuous non-road colours and retain existing bright lane paint.
    """
    if not core.any():
        return np.zeros(core.shape, 'f')
    distance = cv2.distanceTransform((~core).astype('uint8'), cv2.DIST_L2, 5)
    yn, yp = _gray(native.astype('f')), _gray(proposal.astype('f'))
    paint = (yn > 141) | ((yn > 111) & (np.ptp(native, axis=-1) > 40))
    credible = (yp >= 36) & (yp <= 155) & (np.ptp(proposal, axis=-1) <= 52)
    lift = _smooth((yp-yn-4)/16.)*_smooth((14.-distance)/9.)
    shoulder = (distance < 14) & (yn < 78) & (lift > 0)
    candidate = (core | shoulder) & safe & ~paint & credible
    _, components = cv2.connectedComponents(candidate.astype('uint8'))
    keep_ids = np.unique(components[core & candidate])
    keep = np.isin(components, keep_ids) & candidate
    # The edge tapers while the core keeps the exact full static correction.
    edge = cv2.distanceTransform(keep.astype('uint8'), cv2.DIST_L2, 5)
    return (_smooth(edge/3.)*np.where(core, 1., lift)*keep).astype('f')


def compose(source, target, layers, roster, tags, road, residual):
    geometry = dict(target, static_visible=layers['static_visible'])
    joint = layers['rgb_linear']
    native = rgb8(joint)
    full, correction = visible_transfer(layers, residual)
    core, safe = vacancy(source, geometry, roster, tags, road)
    proposal = rgb8(full)
    weight = fit_window(core, safe, native, proposal)
    limited = rgb8(joint + weight[..., None]*correction)
    changed = (limited != native).any(axis=-1)
    protected = (geometry['owner'] != 0) | (geometry['alpha']-layers['static_visible'] > .01)
    require(not np.any(changed & (~safe | protected | (weight == 0))), 'Update outside eligible road')
    require(not np.any(weight[~safe]), 'Non-road surface weight')
    masks = dict(mask=weight, eligible=safe, vacancy=core, changed=changed)
    stats = dict(vacated_road_pixels=int(core.sum()), changed_pixels=int(changed.sum()),
                 protected_changes=int((changed & protected).sum()),
                 changes_outside_support=int((changed & ~safe).sum()),
                 full_visibility_changes=int(np.any(native != proposal, axis=-1).sum()),
                 full_visibility_dynamic_changes=int((np.any(native != proposal, axis=-1) & protected).sum()))
    for name, rgb in [('native', native), ('full_visibility', proposal), ('restricted', limited)]:
        gray = _gray(rgb.astype('f'))[core]
        stats[name] = dict(dark_below_40=int((gray < 40).sum()),
                           median_luma=float(np.median(gray)) if gray.size else None)
    # Transport only static colour. Do not store source vehicle imagery as a donor.
    static = np.clip(layers['static_rgb'] + residual, 0, 1).astype('f')
    static[weight == 0] = 0
    surface = dict(rgb=static, weight=weight, K=geometry['K'],
                   T_map_camera=geometry['T_map_camera'], owner=geometry['owner'])
    return dict(full_visibility=proposal, restricted=limited), masks, stats, surface


def transport(surface, target, roster, road):
    """Warp an accepted road anchor onto another camera pose of the same sensor.

    The caller supplies current native_rgb, owner, alpha, static_visible, K
    and T_map_camera. No source RGB outside the signed support is sampled.
    """
    xy, z, valid = rays(target, road)
    uv, inside = locate(xy, z, surface)
    safe = safe_static(target, roster, xy, valid & inside)
    weight = np.asarray(surface['weight'], 'f')
    require(weight.shape == surface['owner'].shape and np.isfinite(weight).all()
            and np.all((0 <= weight) & (weight <= 1))
            and not np.any(weight[surface['owner'] != 0]), 'Bad anchor')
    w = cv2.remap(weight, uv, None, cv2.INTER_LINEAR)
    premul = cv2.remap(surface['rgb']*weight[..., None], uv, None, cv2.INTER_LINEAR)
    colour = premul / np.maximum(1e-7, w[..., None])
    native = target['native_rgb']
    w *= safe & (_gray(native.astype('f')) < 141)
    w *= np.clip(target['static_visible'], 0, 1)
    result = rgb8(native.astype('f')/255 + w[..., None]*(colour-native.astype('f')/255))
    require(np.array_equal(result[~safe], native[~safe]), 'Transport affected protected pixels')
    return result, w
