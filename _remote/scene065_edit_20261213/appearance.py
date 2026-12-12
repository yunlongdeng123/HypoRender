"""Appearance-only reprojection for the scene-065 raw070 35K rig.

Geometry, roster and occlusion always come from the renderer. RGB is uint8 RGB
at native 480x320, not OpenCV channel order. All transforms left-multiply map
coordinates. K uses integer pixel centers, z is camera-axis depth in meters.
"""
from pathlib import Path
import cv2
import numpy as np


from scene import NAMES
STATIC = 0
A3, A9, A20 = (NAMES[key] for key in ('a3', 'a9', 'a20'))
H, W = 320, 480
_Y, _X = np.indices((H, W), dtype=np.float32)
_I = np.eye(4)


def load_road(path):
    """Read only the small pre-anchor road reference produced by appearance_check."""
    with np.load(Path(path), allow_pickle=False) as f:
        a = {name: f[name] for name in
             ('origin', 'step', 'height', 'rgb', 'votes', 'spread', 'timestamps')}
    t = a['timestamps']
    if t.size < 3 or not (np.all(np.diff(t) > 0) and t[0] >= 20 and t[-1] < 70):
        raise ValueError('expect independent observations before raw070')
    if (a['rgb'].shape != (400, 600, 3) or a['origin'].shape != (2,)
            or a['step'].item() != .04 or a['votes'].max() > t.size
            or any(a[key].shape != (400, 600) for key in ('height', 'votes', 'spread'))
            or not all(np.isfinite(v).all() for v in a.values())):
        raise ValueError('invalid pre-anchor road reference')
    return a


def _core(mask, r=1):
    return cv2.erode(mask.astype('uint8'), np.ones((2*r+1, 2*r+1), 'uint8'),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def _sample(array, u, v, linear=False):
    return cv2.remap(array, u, v, cv2.INTER_LINEAR if linear else cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _warp_depth(K, T, delta, motions, depth, owner):
    # Inverse-map each target surface point to its original camera, never move
    # a vehicle as a 2D cutout. The static projection also identifies vacancies.
    invK, invT = np.linalg.inv(K), np.linalg.inv(T)
    target = delta @ T
    u, v, d = _X.copy(), _Y.copy(), depth.copy()

    def project(M, use):
        A = K @ M[:3]
        B = A[:, :3] @ invK
        xs, ys, z = _X[use], _Y[use], depth[use]
        def component(i):
            return (B[i, 0]*xs + B[i, 1]*ys + B[i, 2])*z + A[i, 3]
        d[use] = component(2)
        denom = np.maximum(.01, d[use])
        u[use], v[use] = component(0)/denom, component(1)/denom

    if not np.allclose(delta, _I, rtol=0, atol=1e-8):
        project(invT @ target, np.s_[:, :])
    for tag, motion in motions.items():
        use = owner == tag
        if use.any():
            project(invT @ np.linalg.inv(motion) @ target, use)
    return u, v, d


def _valid(frame):
    return (frame['alpha'] > .55) & (frame['depth'] > .2) & (frame['depth'] < 120.)


def _support(frame, u, v, d, owner):
    # Reject cross-instance bilinear footprints and mixed-depth boundaries.
    # A candidate must land inside the donor's silhouette with consistent depth.
    o = frame['owner']
    lo = cv2.erode(o, np.ones((3, 3), 'uint8'))
    hi = cv2.dilate(o, np.ones((3, 3), 'uint8'))
    pure = _sample(((lo == hi) & _core(_valid(frame))).astype('uint8'), u, v) != 0
    z = _sample(frame['depth'], u, v, True)
    good = ((u >= 1) & (v >= 1) & (u < W-2) & (v < H-2) & (d > .2) &
            pure & (_sample(o, u, v) == owner))
    # Continuous roll-off to avoid a hard color step at a depth cutoff.
    return good * np.clip((1.-np.abs(d-z)/(.15+.045*d.clip(min=0)))*2., 0., 1.)


def _feather(w):
    # The blur never widens the support mask.
    return np.minimum(w, cv2.GaussianBlur(w, (5, 5), .85))


def _road_sample(atlas, region, K, cam, target):
    """Only sample measured pre-anchor colors near the *current* 3D road surface."""
    y, x = np.where(region)
    z = target['depth'][y, x]
    rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(K).T
    points = (rays * z[:, None]) @ cam[:3, :3].T + cam[:3, 3]
    ij = (points[:, :2]-atlas['origin'])/atlas['step']
    ix, iy = np.rint(ij).astype(int).T
    h, w = atlas['height'].shape
    inside = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
    idx = np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)
    gap = np.abs(atlas['height'][idx]-points[:, 2])
    ok = (inside & (gap < .22) & (z > 2) & (z < 32)
          & (atlas['votes'][idx] >= 3) & (atlas['spread'][idx] <= 14.))
    donor = atlas['rgb'][idx]
    # Preserve lane paint and texture already consistent with the measurements.
    error = np.abs(donor-target['rgb'][y, x]).mean(axis=-1)
    weight = ok * np.clip((error - 9.)/24., 0., 1.)
    return (y, x), donor, weight


def _check(frame):
    if (frame['rgb'].shape != (H, W, 3) or frame['rgb'].dtype != np.uint8 or
            frame['owner'].dtype != np.uint8 or
            any(frame[k].shape != (H, W) for k in ('depth', 'alpha', 'owner')) or
            any(not np.isfinite(frame[k]).all() for k in ('alpha', 'depth'))):
        raise ValueError('expected 35K RGB, owner, opacity and finite depth')


def refine(source, target, K, T, delta, motions, removed, reference, deleted=None, road=None):
    """Produce a candidate and a matched visible-surface-only control.

    reference is the 832x480 unedited ReCam output from this exact exposure.
    deleted is optional and front-only. Use a dict with the 480x320 Qwen
    composite and the matching A9-absent depth/alpha/owner. native_rgb, if
    supplied, protects target darkening due to changes in the receiver shadows.
    confidence denotes blending weight, not a calibrated correctness probability.
    """
    _check(source)
    _check(target)
    if reference.shape != (480, 832, 3) or reference.dtype != np.uint8:
        raise ValueError('expected ReCam 832x480 RGB')
    K, T, delta = (np.asarray(m, dtype=float) for m in (K, T, delta))
    motions = {int(k): np.asarray(v, dtype=float) for k, v in motions.items()
               if not np.allclose(v, _I, rtol=0, atol=1e-8)}
    removed = {int(k) for k in removed}
    tags = set(motions) | removed
    owner = target['owner']
    if 0 in tags or (removed & motions.keys()) or any((owner == t).any() for t in removed):
        raise ValueError('roster conflicts with rendered instance labels')
    rgb = target['rgb']
    u, v, d = _warp_depth(K, T, delta, motions, target['depth'].astype('f'), owner)
    src_owner = _sample(source['owner'], u, v)
    # During the first phase of queue release A20 moves while A9 stays still.
    # A newly visible pickup surface can project behind A9 in the old view.
    # Only the pickup itself may request this exceptional donor, never the road.
    uncover = np.isin(src_owner, list(tags))
    if A20 in motions:
        uncover |= (owner == A20) & (src_owner == A9)
    exposed = (uncover & (src_owner != owner) & (d > .2) &
               (u >= 0) & (v >= 0) & (u <= W-1) & (v <= H-1))
    body = np.isin(owner, list(motions))
    native = rgb.astype('f')
    visible = _valid(target)
    # Motion reuse is limited to moved bodies, including when the camera moves.
    # Leave the original rendering unchanged on static and unaffected actors.
    w = np.zeros((H, W), 'f')
    control = rgb.copy()
    if body.any():
        # Official preprocessing resizes 480x320 to 832x555 then crops 38 top rows.
        a = (u+.5)*(832./W)-.5
        b = (v+.5)*(555./H)-.5-38.
        inside = (a >= 0) & (a < 831) & (b >= 0) & (b < 479)
        support = _support(source, u, v, d, owner)
        prior = _sample(reference, a, b, True).astype('f')
        # Transfer appearance residuals, preserving native changes in shading.
        baseline = _sample(source['rgb'], u, v, True).astype('f')
        weight = _feather(support * inside * _core(body & visible))
        adjustment = np.clip(prior-baseline, -64., 64.)
        w[:] = .85*weight
        control = np.uint8(np.clip(np.rint(native+w[..., None]*adjustment), 0., 255.))
    prior_mask = w > 0
    result = control.astype('f')
    qwen = np.zeros_like(w)
    freed = exposed & (src_owner == A9) & visible & ((owner == STATIC) | (owner == A20))
    if deleted is not None and freed.any():
        safe = _core(freed) & ~prior_mask
        if isinstance(deleted, dict):
            _check(deleted)
            if (deleted['owner'] == A9).any():
                raise ValueError('expected A9-free donor geometry')
            qwen = _support(deleted, u, v, d, owner) * safe
            donor = _sample(deleted['rgb'], u, v, True)
            if 'native_rgb' in deleted:
                neutral = _sample(deleted['native_rgb'], u, v, True).astype('f')
                darkening = (neutral-native).mean(axis=-1)
                qwen[(owner == STATIC) & (darkening > 6.)] = 0.
        elif tags == {A9} and np.allclose(delta, _I, rtol=0, atol=1e-8):
            # The uncalibrated single image is never used for a changed viewpoint
            # or simultaneous actor motion. Only the isolated A9 case is allowed.
            if deleted.shape != rgb.shape or deleted.dtype != np.uint8:
                raise ValueError('expected native-size Qwen composite')
            qwen[:] = safe
            donor = deleted
        if qwen.any():
            qwen = _feather(qwen)
            result += (donor-result)*qwen[..., None]
            w += qwen
    road_w = np.zeros_like(w)
    road_region = exposed & (src_owner == A3) & (owner == STATIC)
    if road is not None and road_region.any():
        region = _core(road_region & visible, 2)
        if 'shadow' in target:
            # Optional boolean true means explicitly shadowed.
            if target['shadow'].dtype == bool:
                region &= ~target['shadow']
        if region.any():
            idx, donor, weight = _road_sample(road, region, K, delta @ T, target)
            road_w[idx] = weight
            road_w = _feather(road_w)
            result[idx] += road_w[idx][:, None]*(donor-result[idx])
            w += road_w
    result = np.uint8(np.clip(np.rint(result), 0., 255.))
    repair = (qwen > 0) | (road_w > 0)
    pending = exposed & ~repair
    changed = (result != rgb).any(axis=-1)
    outside = changed & ~(body | exposed)
    if outside.any() or (changed & (w <= 0)).any() or (prior_mask & repair).any():
        raise RuntimeError('appearance transfer escaped the edit support')
    masks = dict(body=body, exposed=exposed, prior=prior_mask, repair=repair,
                 qwen=qwen > 0, road=road_w > 0, unresolved=pending, changed=changed)
    stats = {k+'_pixels': int(v.sum()) for k, v in masks.items()}
    stats['outside_support_changes'] = int(outside.sum())
    stats['dark_before'] = int(((cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 40) & road_region).sum())
    stats['dark_after'] = int(((cv2.cvtColor(result, cv2.COLOR_RGB2GRAY) < 40) & road_region).sum())
    stats['a3_static_exposed'] = int(road_region.sum())
    return dict(rgb=result, confidence=w, control=control, stats=stats,
                **{k+'_mask': v for k, v in masks.items()})
