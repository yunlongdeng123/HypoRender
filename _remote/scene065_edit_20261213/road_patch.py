"""Raw070 A3 vacancy repair from measured pre-anchor asphalt.

All inputs and returned pixel maps are in the target camera. Colours are RGB.
The archive is in map metres, with one 4 cm cell per sample. Interpolated
asphalt is an appearance proposal only, never a depth or occupancy update.
"""
import cv2
import numpy as np


def _smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def _gray(x):
    return x[..., 0]*.299 + x[..., 1]*.587 + x[..., 2]*.114


def _sample(grid, u, v):
    # Avoid OpenCV's 32767 pixel limit for long point lists.
    return np.concatenate([cv2.remap(grid, u[i:i+30000, None], v[i:i+30000, None],
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
                           for i in range(0, len(u), 30000)])


def _intersections(K, T, road, x, y):
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(K).T @ T[:3, :3].T
    step = float(road['step'])
    origin, z0 = road['origin'], T[2, 3]
    height = np.asarray(road['height'], 'f')
    h, w = height.shape
    z = np.median(height)
    dz = np.where(abs(rays[:, 2]) > .02, rays[:, 2], 1.)
    # The point on the *rendered* ray may hit a residual Gaussian above
    # the road. Intersect the independently fitted height field instead.
    for _ in range(6):
        d = (z-z0)/dz
        xy = T[:2, 3] + rays[:, :2]*d[:, None]
        u, v = ((xy-origin)/step).astype('f').T.copy()
        z = _sample(height, u, v)
    ok = ((u >= 1) & (u < w-2) & (v >= 1) & (v < h-2) &
          (d > 2.) & (d < 32.) & (abs(rays[:, 2]*d+z0-z) < .02))
    return xy, d, u, v, ok


def _asphalt(road, u, v):
    rgb = np.asarray(road['rgb'], 'f')
    votes, spread = road['votes'], road['spread']
    valid = (votes >= 3) & (spread <= 14.)
    if not valid.any():
        return None
    gray = _gray(rgb)
    central = np.median(gray[valid])
    # Do not diffuse lane paint or the darker cast shadows into a gap.
    valid &= (gray > max(45., central-32.)) & (gray < central+28.) & (np.ptp(rgb, axis=2) < 42.)
    if not valid.any():
        return None
    step = float(road['step'])
    distance = cv2.distanceTransform((~valid).astype('uint8'), cv2.DIST_L2, 5)*step
    gap = _sample(distance, u, v)
    quality = valid.astype('f') * np.minimum(votes.astype('f')/6., 1.) / (1.+(spread/10.)**2)
    packed = np.dstack((rgb*quality[..., None], quality)).astype('f')
    # Normalized convolution never interpolates the zero fill of empty cells.
    # Pool at half/quarter resolution for the larger kernels, retaining world
    # distances in metres and the half-pixel origin of each new grid.
    result = np.zeros((len(u), 3), 'f')
    support = np.zeros(len(u), 'f')
    for stride, radius in ((4,.72), (2,.26), (1,.075)):
        block = packed if stride == 1 else cv2.resize(packed, None, fx=1./stride, fy=1./stride,
                                                     interpolation=cv2.INTER_AREA)
        field = cv2.GaussianBlur(block, (0, 0), radius/(step*stride), borderType=cv2.BORDER_CONSTANT)
        sample = _sample(field, (u+.5)/stride-.5, (v+.5)/stride-.5)
        mass = sample[:, 3]
        weight = _smooth((mass-.001)/.08)
        color = sample[:, :3] / np.maximum(mass[:, None], 1e-7)
        blend = np.where(support > 0, weight, 1.)
        result += (color-result)*blend[:, None]
        support = np.maximum(support, mass)
    confidence = _smooth((1.8-gap)/.55) * _smooth((support-.0005)/.012)
    return result, confidence


def recover(target, K, T, road, source_region, active_pose):
    """Return RGB donor, continuous weight and admissible static repair mask.

    Use result += (donor-result)*weight[...,None]. The mask includes a bounded
    shoulder around the source region. Recompute the edit-support audit with it.
    """
    K, T = np.asarray(K, float), np.asarray(T, float)
    native = target['rgb']
    owner = target['owner']
    source = np.asarray(source_region, bool) & (owner == 0)
    donor = native.copy()
    weight = np.zeros(owner.shape, 'f')
    empty = np.zeros_like(source)
    if not source.any() or road is None:
        return donor, weight, empty
    dist = cv2.distanceTransform((~source).astype('uint8'), cv2.DIST_L2, 5)
    protected = cv2.dilate((owner != 0).astype('uint8'), np.ones((3,3), 'uint8')) > 0
    if 'shadow' in target:
        protected |= np.asarray(target['shadow'], bool)
    y, x = np.where((dist <= 54.) & ~protected)
    if not len(y):
        return donor, weight, empty
    xy, depth, u, v, support = _intersections(K, T, road, x, y)
    if not support.any():
        return donor, weight, empty
    contact=np.zeros_like(depth)
    if active_pose is not None:
        pose = np.asarray(active_pose, float)
        local = (xy-pose[:2, 3]) @ pose[:2, :2]
        # A3 is 4.16 m x 1.73 m. Preserve the moving footprint and a margin
        # for its receiver shadow, including the longer sunward-side penumbra.
        contact=_smooth((2.77-abs(local[:,0]))/1.07)*_smooth((1.58-abs(local[:,1]-.13))/.94)
    # The visible gap close to the camera may extend well beyond the old
    # silhouette. Outside the silhouette limit extension in projected metres.
    radius = np.clip(1.23*K[0,0]/np.maximum(depth, 1.), 6., 54.)
    shoulder = _smooth((radius-dist[y,x]) / np.maximum(.26*radius, 3.))
    support &= shoulder > 0
    samples = _asphalt(road, u, v)
    if samples is None:
        return donor, weight, empty
    color, confidence = samples
    ref = native[y, x].astype('f')
    gray = _gray(ref)
    # Match the current exposure with unedited asphalt around the vacancy.
    # Only near-consensus pixels contribute; remove the median colour shift.
    rim = (support & (confidence > .65) & ~source[y,x] & (dist[y,x] > 6) &
           (np.max(abs(ref-color),axis=1) < 24.) & (np.ptp(ref,axis=1) < 30.))
    if rim.sum() >= 32:
        color += np.clip(np.median(ref[rim]-color[rim], axis=0), -12., 12.)
    # Preserve existing bright paint and avoid painting it into unobserved
    # neighbours. A low-frequency disagreement is required outside the old car.
    asphalt = _gray(color)
    # Retain elongated lane paint. Ignore small specular islands left in the old body.
    bright = np.zeros(owner.shape, 'uint8')
    bright[y,x] = gray > np.maximum(125., asphalt+25.)
    _, components, area, _ = cv2.connectedComponentsWithStats(bright)
    paint = (bright[y,x] > 0) & ((area[components[y,x],4] >= 20) | ~source[y,x])
    loss = asphalt-gray
    tint = np.ptp(ref-color, axis=1)
    residual = np.maximum(_smooth((loss-5.)/15.), _smooth((tint-9.)/20.))
    suspect = np.zeros(owner.shape, 'uint8')
    suspect[y,x] = support & ~paint & (confidence > .01) & ((loss > 9.) | (tint > 13.))
    _, labels = cv2.connectedComponents(suspect)
    linked = np.unique(labels[source & (suspect > 0)])
    joined = np.isin(labels[y,x], linked)
    # Reconstruct the old body interior even on bright mixed-colour lobes,
    # but outside it only correct anomalies connected to the old footprint.
    interior = source[y,x]
    residual = np.where(interior, np.maximum(residual, _smooth((abs(loss)-8.)/19.)), residual)
    # A short colour ramp avoids the former bright outline of each residual lobe.
    halo = np.zeros(owner.shape, 'uint8')
    halo[y,x] = interior | joined
    soft = cv2.GaussianBlur(halo.astype('f'), (13,13), 2.7)[y,x]
    accept = support & (confidence > .01) & ~paint & (interior | joined | (soft>.04))
    residual = np.maximum(residual*(interior | joined), _smooth(soft*1.25))
    candidate = np.zeros(owner.shape, 'f')
    candidate[y,x] = accept*shoulder*confidence*residual
    # Feather the boundary while keeping the support and actor veto exact.
    mask = np.zeros_like(source)
    mask[y,x] = accept
    blurred = cv2.GaussianBlur(candidate, (5,5), .8)
    weight[y,x] = np.minimum(confidence, .5*blurred[y,x]+.5*candidate[y,x])*accept
    adjusted=color*(1.-.48*contact[:,None])
    donor[y,x] = np.rint(adjusted).clip(0, 255).astype('uint8')
    donor[~mask] = native[~mask]
    return donor, weight, mask
