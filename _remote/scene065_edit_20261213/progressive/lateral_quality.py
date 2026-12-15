"""Scene-065 single-frame lateral displacement diagnostics on CPU.

The two native views define a local *expected* image motion. ReCam is searched
independently, including zero and opposite motions. No 3D truth or release
decision is inferred. Coordinates and errors are in the 832 x 480 canvas.
"""
from collections import defaultdict

import cv2
import numpy as np


def _r(value):
    return round(float(value), 4)


def _peak(a, b, c):
    denom = 2.0 * b - a - c
    return float(np.clip(.5 * (c - a) / denom, -.5, .5)) if denom > 1e-6 else 0.


def _match(src, dst, x, y, reach):
    """Unseeded normalized correlation on half-resolution images."""
    radius = 6
    rx, ry = reach
    left, top = max(0, x - radius - rx), max(0, y - radius - ry)
    area = dst[top:y + radius + ry + 1, left:x + radius + rx + 1]
    patch = src[y - radius:y + radius + 1, x - radius:x + radius + 1]
    if patch.std() < 3.5:
        return None
    scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (i, j) = cv2.minMaxLoc(scores)
    if score < .70:
        return None
    dx = _peak(*scores[j, i - 1:i + 2]) if 0 < i < scores.shape[1] - 1 else 0.
    dy = _peak(*scores[j - 1:j + 2, i]) if 0 < j < scores.shape[0] - 1 else 0.
    scores[max(0, j - 2):j + 3, max(0, i - 2):i + 3] = -1
    if scores.max() > score - .045:
        return None  # repeating or ambiguous texture
    return np.array([left + i + radius + dx, top + j + radius + dy])


def _track(src, dst, p, reach=(74, 25)):
    """Reject non-reciprocal matches, including many disocclusions."""
    q = _match(src, dst, *p, reach)
    if q is None:
        return None
    back = _match(dst, src, *np.rint(q).astype(int), reach)
    if back is None or np.linalg.norm(back - p) > 1.:
        return None
    return q


def _motion(images):
    a, b, u, v = [cv2.pyrDown(g) for g in images]
    corners = cv2.goodFeaturesToTrack(a, 280, .003, 7, blockSize=5)
    by_cell = defaultdict(list)
    probed = defaultdict(int)
    native_n = 0
    if corners is not None and not np.array_equal(a, b):
        for p in np.rint(corners[:, 0]).astype(int):
            x, y = p
            cell = x // 32, y // 24
            if not (6 <= x < 410 and 6 <= y < 234) or probed[cell] >= 2:
                continue
            probed[cell] += 1
            q = _track(a, b, p)
            if q is None:
                continue
            d = (q - p) * 2
            dist = np.linalg.norm(d)
            if dist < 2.5 or abs(d[0]) < abs(d[1]):
                continue
            native_n += 1
            ref = _track(a, u, p, reach=(6, 6))
            if ref is None:
                continue
            ref = np.rint(ref).astype(int)
            out = _track(u, v, ref)
            if out is None:
                continue
            observed = (out - ref) * 2
            by_cell[cell].append((observed @ d / (d @ d),
                                  np.linalg.norm(observed - d), dist))

    n = sum(map(len, by_cell.values()))
    data = dict(native_n=native_n, n=n, cells=len(by_cell), reliable=False,
                retention=None, iqr=None, epe_px=None, native_px=None)
    if by_cell:
        # Cell votes keep a densely textured area from dominating the statistic.
        ratios, errors, distances = np.array(
            [np.median(values, axis=0) for values in by_cell.values()]).T
        low, median, high = np.percentile(ratios, [25, 50, 75])
        data.update(retention=_r(median), iqr=_r(high - low),
                    epe_px=_r(np.median(errors)), native_px=_r(np.median(distances)),
                    reliable=bool(n >= 8 and len(by_cell) >= 6 and n >= .25 * native_n
                                  and high - low <= .5))
    return data


def _pole(gray):
    """Find a tall bright post against darker flanks. No target x is assumed."""
    ys = np.arange(5, 480, 10)
    profiles = cv2.boxFilter(gray, cv2.CV_32F, (5, 9))[ys]
    flank = 23
    level = profiles[:, flank:-flank]
    contrast = level - np.maximum(profiles[:, :-2 * flank], profiles[:, 2 * flank:])
    ridge = np.where(level >= 135, np.clip(contrast - 15, 0, 60), 0)
    # A high score requires persistent support up the image, including sky.
    slopes = np.arange(-.1, .101, .01)
    delta = np.rint(slopes[:, None] * (ys - 240)).astype(int)
    cols = np.arange(ridge.shape[1])
    indices = delta[:, :, None] + cols
    strengths = np.take_along_axis(ridge[None], np.clip(indices, 0, cols[-1]), 2)
    strengths[(indices < 0) | (indices > cols[-1])] = 0
    scores = strengths.mean(axis=1)
    k, j = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[k, j]
    if best < 12:
        return None
    # A second comparable full-height feature may be a ghost or another post.
    other = scores[:, np.abs(cols - j) > 28].max()
    xy, widths = [], []
    gap = worst = 0
    for y, profile, centre in zip(ys, profiles, j + flank + delta[k]):
        gap += 10
        if flank <= centre < len(profile) - flank:
            peak = centre - 10 + int(profile[centre - 10:centre + 11].argmax())
            bg = max(profile[centre - flank], profile[centre + flank])
            if profile[peak] >= 135 and profile[peak] - bg > 20:
                threshold = (profile[peak] + bg) / 2
                lo = hi = peak
                while lo > 0 and profile[lo - 1] >= threshold:
                    lo -= 1
                while hi + 1 < len(profile) and profile[hi + 1] >= threshold:
                    hi += 1
                if 5 <= hi - lo + 1 <= 44:
                    xy.append([y - 240, (lo + hi) / 2])
                    widths.append(hi - lo + 1)
                    gap = 0
        worst = max(worst, gap)
    if len(xy) < len(ys) * .4:
        return None
    y, x = np.array(xy).T
    slope, centre = np.polyfit(y, x, 1)
    residuals = np.abs(x - centre - slope * y)
    return dict(x_px=_r(centre), width_px=_r(np.median(widths)),
                bend_px=_r(np.percentile(residuals, 90)), gap_px=worst,
                coverage=_r(len(x) / len(ys)), ambiguous=bool(other >= best * .60))


def _pole_motion(images):
    src, dst = map(_pole, images[:2])
    if src is None or dst is None:
        return None
    before, after = map(_pole, images[2:])
    target = dst["x_px"] - src["x_px"]
    result = dict(native0=src, native1=dst, before=before, after=after,
                  native_dx_px=_r(target), dx_px=None, retention=None, reliable=False)
    if before is not None and after is not None:
        dx = after["x_px"] - before["x_px"]
        result["dx_px"] = _r(dx)
        if abs(target) >= 2.5:
            result["retention"] = _r(dx / target)
            result["reliable"] = (abs(before["x_px"] - src["x_px"]) <= 12
                                  and all(not d["ambiguous"] and d["coverage"] >= .7
                                          for d in (src, dst, before, after)))
    return result


def evaluate(native0, native1, before, after, cam, raw):
    """Return a small JSON-safe diagnostic for four synchronized RGB arrays.

    n/native_n gives observed support relative to trackable moving native sites.
    retention is the median signed displacement projection ratio across cells
    (one retained, zero collapsed, negative reversed). epe_px includes transverse
    errors. reliable describes match support and dispersion only. Missing
    evidence yields None. pole characterizes the bright front-left post near
    raw058 independently, including width, centreline bends and gaps.
    """
    if cam not in ("front_left", "front", "front_right"):
        raise ValueError("Unknown camera")
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or not 0 <= raw < 199:
        raise ValueError("Expected integer raw in 0..198")
    frames = native0, native1, before, after
    if any(not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
           or frame.shape != (480, 832, 3) for frame in frames):
        raise ValueError("Expected four 480 x 832 x 3 uint8 RGB images")
    images = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    return dict(camera=cam, raw=int(raw), **_motion(images),
                pole=_pole_motion(images) if cam == "front_left" else None)
