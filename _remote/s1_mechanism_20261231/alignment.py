"""Frozen RGB translation probe. Coordinates are native render pixels.

Fit one translation on each set of alternating 12px squares independently.
Evaluate each pixel with the translation from the opposite set. No test RGB
is used for fit, rejection, or deciding whether to apply the correction.
Offsets give the source location in the prediction relative to the GT pixel.
"""
import cv2
import numpy as np


LIMIT = 3
BLOCK = 12
MIN_PIXELS = 32


def _shift(image, x, y):
    if x == y == 0:
        return image
    return cv2.warpAffine(image, np.float32([[1, 0, x], [0, 1, y]]),
                          image.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _mse(gt, image, mask, n):
    return float(cv2.norm(gt, image, cv2.NORM_L2SQR, mask)) / (3 * n)


def _energy(image, mask, n):
    # Average squared spatial gradient across pixels and RGB channels.
    return sum(float(cv2.norm(cv2.Sobel(image, cv2.CV_32F, dx, 1-dx, ksize=3,
                                         scale=1/8), cv2.NORM_L2SQR, mask))
               for dx in (0, 1)) / (3 * n)


def _fit(gt, pred, mask, n):
    def score(x, y):
        return _mse(gt, _shift(pred, x, y), mask, n), x*x + y*y, x, y

    integer = min(score(x, y) for x in range(-LIMIT, LIMIT+1)
                  for y in range(-LIMIT, LIMIT+1))
    best = integer
    for step in (.5, .25, .125):
        x, y = best[2:]
        for dx in (-step, 0, step):
            for dy in (-step, 0, step):
                if (dx or dy) and max(abs(x+dx), abs(y+dy)) <= LIMIT:
                    best = min(best, score(x+dx, y+dy))
    return integer[2:], best[2:], best[0]


def probe(gt, pred, body, core):
    """Compare raw vs integer vs subpixel shift RGB MSE and Sobel energy.

    The integer control separates unresampled translation from possible
    smoothing due to subpixel interpolation. Errors are in 8-bit units².
    All metrics use the same fixed region and pool by test pixel count.
    """
    body = np.asarray(body, dtype=bool)
    core = np.zeros_like(body) if core is None else np.asarray(core, dtype=bool)
    if body.ndim != 2 or gt.shape != pred.shape or gt.shape != body.shape + (3,):
        raise ValueError("Expected matching HxWx3 images and HxW masks")
    if core.shape != body.shape or np.any(core & ~body):
        raise ValueError("Core must be a subset of the body")
    if gt.dtype != np.uint8 or pred.dtype != np.uint8:
        raise ValueError("RGB images must be uint8")
    # Allow the full translation search plus the 1px Sobel stencil. Keep the
    # same pixels for every candidate, including shifts touching the limit.
    size = 2*(LIMIT+1)+1
    safe = cv2.erode(body.astype('uint8'), np.ones((size, size), 'uint8'),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    safe &= core
    y, x = np.ogrid[:body.shape[0], :body.shape[1]]
    board = (x//BLOCK + y//BLOCK) % 2
    masks = [(safe & (board == k)) for k in (0, 1)]
    counts = [int(m.sum()) for m in masks]
    n = sum(counts)
    if min(counts) < MIN_PIXELS:
        return dict(ok=False, n=n, n_by_fold=counts, reason='small_core')
    gt, pred = gt.astype('float32'), pred.astype('float32')
    xy = []
    mse_int = mse1 = grad1 = fit_mse = 0.
    for k in (0, 1):
        integer, delta, loss = _fit(gt, pred, masks[k], counts[k])
        xy.append(list(delta))
        test, size_test = masks[1-k], counts[1-k]
        moved = _shift(pred, *delta)
        fit_mse += loss * counts[k] / n
        mse_int += _mse(gt, _shift(pred, *integer), test, size_test) * size_test / n
        mse1 += _mse(gt, moved, test, size_test) * size_test / n
        grad1 += _energy(moved, test, size_test) * size_test / n
    grad_gt = _energy(gt, safe, n)
    grad0 = _energy(pred, safe, n)
    return dict(ok=True, n=n, n_by_fold=counts, mse0=_mse(gt, pred, safe, n),
                mse_int=mse_int, mse1=mse1, mse_fit=fit_mse,
                grad_gt=grad_gt, grad0=grad0, grad1=grad1,
                grad_ratio=grad0/grad_gt if grad_gt else None, xy=xy,
                shift=float(np.linalg.norm(xy, axis=1).mean()),
                disagreement=float(np.linalg.norm(np.subtract(*xy))),
                boundary=sum(max(map(abs, d)) == LIMIT for d in xy))
