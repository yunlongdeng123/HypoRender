"""Spatial two-fold diagnostic on frozen RGB crops. No model state is changed."""
import cv2
import numpy as np

METHOD = (
    "Common pixels = core intersect body eroded by 4 px, including crop borders. "
    "Two folds of alternating 12 px squares, both directions. Fit source offsets "
    "by RGB MSE on just the fit fold, separately for whole car and each fixed "
    "48 px square; tiles with <64 fit pixels inherit the global fit. No selection "
    "using held pixels. Per-axis inclusive ±3 px, exhaustive 1/8 px bilinear grid "
    "and separate integer-only grid. Ties prefer smaller displacement. Errors "
    "are held 8-bit RGB MSE pooled by pixel count within a frame. Shift is mean "
    "offset magnitude, deviation is mean distance to global offset, boundary "
    "rate is local search-limit fraction, local_support is fraction with ≥64 "
    "fit pixels in their own tile, all weighted by held pixel count. "
    "Aggregates weight valid frames equally. Negative delta_mse = local better; "
    "fraction = (global-local)/global. Paired 95% percentile CI from 4096 block "
    "resamples of up to 5 consecutive times within actor, grouping simultaneous "
    "views when tagged actor/raw. Untagged inputs use consecutive list positions. "
    "CI suppressed below 3 blocks. Diagnostic only, conditional on this sequence."
)
FIELDS = ('n', 'tiles', 'mse0', 'mse_global', 'mse_local', 'mse_global_int',
          'mse_local_int', 'shift_global', 'shift_local', 'local_deviation',
          'boundary_rate', 'local_support')


def _grid():
    # For four neighbouring integer predictions p_i and bilinear weights w_i:
    # ||gt - sum w_i p_i||² = sum w_i ||gt-p_i||² - sum_{i<j} w_i*w_j ||p_i-p_j||².
    # Therefore 49 integer losses and the six pair distances per unit cell
    # suffice to evaluate all 2401 offsets without rewarping the image.
    offsets = [(x, y) for y in range(-3, 4) for x in range(-3, 4)]
    pairs = [(i, j) for i in range(4) for j in range(i+1, 4)]
    terms = []
    for y in range(6):
        for x in range(6):
            v = [7*y+x+k for k in (0, 1, 7, 8)]
            terms.append([(i, -1) for i in v] + [(v[i], v[j]) for i, j in pairs])
    unique, indices = np.unique(np.array(terms).reshape(-1, 2), axis=0, return_inverse=True)
    xy = np.array(sorted([(x/8, y/8) for x in range(-24, 25) for y in range(-24, 25)],
                         key=lambda z: z[0]**2 + z[1]**2))
    base = np.minimum((xy+3).astype(int), 5)
    cell = base[:, 1]*6 + base[:, 0]
    x, y = (xy+3-base).T
    w = np.stack([(1-x)*(1-y), x*(1-y), (1-x)*y, x*y])
    coeff = np.vstack([w, *[-w[i]*w[j] for i, j in pairs]])
    return offsets, unique, indices.reshape(36, 10)[cell].T, coeff, xy


_OFF, _PAIRS, _TERM, _W, _XY = _grid()
_INT = np.flatnonzero((_XY == np.rint(_XY)).all(1))


def _costs(gt, pred, y, x, labels, tiles):
    """Sum of squared RGB errors for each offset, tile and fit fold."""
    p = pred.astype(np.float32)
    target = gt[y, x].astype(np.float32)
    # Only retain integer samples used by the next row of cells.
    cache = {-1: target}
    s = np.empty((len(_PAIRS), 2*tiles))
    for k, (i, j) in enumerate(_PAIRS):
        for u in (i, j):
            if u not in cache:
                dx, dy = _OFF[u]
                cache[u] = p[y+dy, x+dx]
        d = cache[i] - cache[j]
        e = np.einsum('ij,ij->i', d, d)
        s[k] = np.bincount(labels, weights=e, minlength=2*tiles)
        if i > 0:
            cache.pop(i-1, None)
    cost = np.zeros((len(_XY), 2*tiles))
    for idx, w in zip(_TERM, _W):
        cost += w[:, None] * s[idx]
    return cost.reshape(len(_XY), tiles, 2)


def _choose(cost, counts, grid):
    # No held loss enters the choice, including fallback and ties.
    fit = cost[grid]
    whole = grid[fit.sum(axis=1).argmin(axis=0)]
    local = np.where(counts >= 64, grid[fit.argmin(axis=0)], whole[None, :])
    return whole, local


def _held(cost, global_id, local_id):
    tile = np.arange(cost.shape[1])[:, None]
    test = np.array([1, 0])
    return (float(cost[global_id, tile, test].sum()),
            float(cost[local_id, tile, test].sum()))


def probe(gt, pred, body, core):
    """Input uint8 RGB, full-resolution aligned masks. All displacements in px."""
    body = np.asarray(body, dtype=bool)
    core = np.zeros_like(body) if core is None else np.asarray(core, dtype=bool)
    if body.ndim != 2 or gt.shape != pred.shape or gt.shape != body.shape + (3,):
        raise ValueError("Expected matching HxWx3 images and HxW masks")
    if core.shape != body.shape or np.any(core & ~body):
        raise ValueError("Core must be a subset of the body")
    if gt.dtype != np.uint8 or pred.dtype != np.uint8:
        raise ValueError("RGB images must be uint8")
    valid = cv2.erode(body.astype('uint8'), np.ones((9, 9), 'uint8'),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    y, x = np.nonzero(valid & core)
    n = len(y)
    ids, tile = np.unique((y//48)*((body.shape[1]+47)//48) + x//48, return_inverse=True)
    tiles = len(ids)
    labels = 2*tile + (x//12+y//12) % 2
    counts = np.bincount(labels, minlength=2*tiles).reshape(tiles, 2)
    if counts.sum(0).min() < 32:
        return dict(ok=False, n=n, tiles=tiles, reason='small_core')
    cost = _costs(gt, pred, y, x, labels, tiles)
    global_id, local_id = _choose(cost, counts, np.arange(len(_XY)))
    g, l = _held(cost, global_id, local_id)
    gi, li = _held(cost, *_choose(cost, counts, _INT))
    global_xy, local_xy = _XY[global_id], _XY[local_id]
    held = counts[:, ::-1] / n

    def avg(v):
        return float((held*v).sum())

    return dict(ok=True, n=n, tiles=tiles, mse0=float(cost[0].sum())/(3*n),
                mse_global=g/(3*n), mse_local=l/(3*n),
                mse_global_int=gi/(3*n), mse_local_int=li/(3*n),
                shift_global=avg(np.linalg.norm(global_xy, axis=-1)),
                shift_local=avg(np.linalg.norm(local_xy, axis=-1)),
                local_deviation=avg(np.linalg.norm(local_xy-global_xy, axis=-1)),
                boundary_rate=avg(abs(local_xy).max(axis=-1) == 3),
                local_support=avg(counts >= 64))


def aggregate(list_of_outputs):
    """Paired descriptive block intervals. Supply actor and raw to preserve groups."""
    rows = [v for v in list_of_outputs if v['ok']]
    summary = dict(valid=len(rows), total=len(list_of_outputs), means={},
                   local_vs_global=None, local_vs_global_int=None)
    if not rows:
        return summary
    summary['means'] = {k: float(np.mean([v[k] for v in rows])) for k in FIELDS}
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r.get('actor', ''), {}).setdefault(int(r.get('raw', i)), []).append(i)
    blocks = []
    for by_time in groups.values():
        start = None
        for t in sorted(by_time):
            if start is None or t-start >= 5 or t != previous+1:
                start = t
                blocks.append([])
            blocks[-1].extend(by_time[t])
            previous = t
    size = np.array(list(map(len, blocks)))
    draws = np.random.default_rng(1935).integers(len(blocks), size=(4096, len(blocks)))
    for suffix in ('', '_int'):
        ref = np.array([v['mse_global'+suffix] for v in rows])
        delta = np.array([v['mse_local'+suffix] for v in rows]) - ref
        interval = None
        if len(blocks) >= 3:
            totals = np.array([delta[b].sum() for b in blocks])
            boot = totals[draws].sum(1) / size[draws].sum(1)
            interval = np.quantile(boot, [.025, .975]).tolist()
        summary['local_vs_global'+suffix] = dict(
            wins=int((delta < 0).sum()), delta_mse=float(delta.mean()),
            fraction=float(-delta.sum()/ref.sum()) if ref.sum() else None,
            blocks=len(blocks), ci95_block=interval)
    return summary
