"""Descriptive, per-primitive temporal diagnostics on frozen residuals.

Inputs per view: raw integer time, sparse visible weights A, signed weights
B=A*b for the longest-axis basis, and Y=GT-native in 8-bit intensity units.
No parameter fitting, validation predictions, or access to other vehicles.
Use aggregate([evaluate(...), ...]) to pool by support, not by actor count.
"""
import numpy as np
from itertools import combinations
from collections import Counter


def _frame(raw, A, B, Y):
    # The source projector builds both matrices with identical CSR sparsity.
    assert A.format == B.format == 'csr' and A.shape == B.shape
    assert np.array_equal(A.indptr, B.indptr) and np.array_equal(A.indices, B.indices)
    assert Y.shape == (A.shape[0], 3) and np.isfinite(Y).all()
    n = A.shape[1]
    m, s, q = np.zeros((3, n))
    dc, detail = np.zeros((2, n, 3))
    # Chunk over nonzeros so a single large crop cannot double CSR memory.
    for off in range(0, A.nnz, 512 * 1024):
        sl = slice(off, min(A.nnz, off + 512 * 1024))
        i = A.indices[sl]
        a = A.data[sl].astype(float)
        b = B.data[sl].astype(float)
        assert np.all(a > 0) and np.all(abs(b) <= a + 1e-6)
        m += np.bincount(i, a, n)
        s += np.bincount(i, b, n)
        q += np.bincount(i, b * b / a, n)
        pix = np.searchsorted(A.indptr, np.arange(sl.start, sl.stop), side='right') - 1
        for channel in range(3):
            y = Y[pix, channel]
            dc[:, channel] += np.bincount(i, a * y, n)
            detail[:, channel] += np.bincount(i, b * y, n)
    # Weighted centering removes any constant RGB offset within a footprint.
    mu = np.divide(s, m, out=np.zeros_like(m), where=m > 0)
    detail -= mu[:, None] * dc
    v = np.maximum(0, q - mu * s)
    assert np.all(v <= m + 1e-5)
    return int(raw), (m, dc), (v, detail)


def _ratio(x, y):
    return float(x / y) if y > 0 else None


def _angles(weights, ux, uy):
    """Conditional random mismatch expectation inside dyadic support bins.

    Keep each source's weight fixed. Reassign the other frame's directions
    uniformly to *different* points of the same support bin and same vehicle.
    The analytical expectation avoids seed dependence. Drop singletons in
    both arms. For pairs use the symmetric average of both time directions.
    """
    if not len(weights):
        return Counter()
    bins = np.floor(np.log2(weights)).astype(int)
    bins -= bins.min()
    counts = np.bincount(bins)[bins]
    keep = counts >= 2
    if not keep.any():
        return Counter()
    def other(u):
        sums = np.column_stack([np.bincount(bins, x) for x in u.T])
        return (sums[bins[keep]] - u[keep]) / (counts[keep] - 1)[:, None]
    w = weights[keep]
    cos = (ux[keep] * uy[keep]).sum(1).clip(-1, 1)
    null = 0.5 * (ux[keep] * other(uy) + uy[keep] * other(ux)).sum(1)
    return Counter(count=int(len(w)), weight=float(w.sum()),
                   dot=float((w * cos).sum()), mismatch=float((w * null).sum()),
                   conflict=float(w[cos < 0].sum()))


def _channel(by_time, threshold):
    total = Counter()
    n = len(next(iter(by_time.values()))[0])
    active = np.zeros(n, int)
    mass = np.zeros(n)
    grad_sum = np.zeros((n, 3))
    grad_norm = np.zeros(n)
    grad_squared = np.zeros(n)
    fields = {}
    for t, (w, g) in by_time.items():
        norm = np.linalg.norm(g, axis=1)
        use = (w >= threshold) & (norm > 1e-8)
        active += use
        mass += w * use
        grad_sum += g * use[:, None]
        grad_norm += norm * use
        grad_squared += norm ** 2 * use
        total.update(dict(mass_all=float(w.sum()), mass_used=float((w * use).sum())))
        unit = np.divide(g, norm[:, None], out=np.zeros_like(g), where=use[:, None])
        fields[t] = (w * use, unit)
    repeat = active >= 3
    total.update(dict(points=n, visible=int((active > 0).sum()), repeated=int(repeat.sum()),
                      mass3=float(mass[repeat].sum()), mass5=float(mass[active >= 5].sum()),
                      grad=float(grad_norm[repeat].sum()),
                      resultant=float(np.linalg.norm(grad_sum[repeat], axis=1).sum()),
                      sign_rms=float(np.sqrt(grad_squared[repeat]).sum())))
    buckets = {k: Counter() for k in ['lag1', 'lag2_4', 'lag5_9', 'lag10plus',
                                      'lag5plus', 'same1', 'same5']}
    for t, u in combinations(sorted(fields), 2):
        lag = u - t
        a, x = fields[t]
        b, y = fields[u]
        w = np.minimum(a, b)
        mask = w > 0
        stats = _angles(w[mask], x[mask], y[mask])
        stats.update(pairs=1, available=float((a.sum() + b.sum()) / 2))
        key = 'lag1' if lag == 1 else 'lag2_4' if lag <= 4 else 'lag5_9' if lag <= 9 else 'lag10plus'
        buckets[key].update(stats)
        if lag >= 5:
            buckets['lag5plus'].update(stats)
        # Same anchor, same primitive, same weights for adjacent and 5-frame lag.
        # Average both forward and backward triplets to limit time-order bias.
        if lag == 5:
            for start, step in [(t, 1), (u, -1)]:
                if start + step not in fields:
                    continue
                ref, xx = fields[start]
                near, yy = fields[start + step]
                far, zz = fields[start + 5 * step]
                joint = np.minimum(w, near)
                ok = joint > 0
                for name, target in [('same1', yy), ('same5', zz)]:
                    angles = _angles(joint[ok], xx[ok], target[ok])
                    angles.update(pairs=1, available=float((ref.sum() + near.sum() + far.sum()) / 3))
                    buckets[name].update(angles)
    return dict(threshold=threshold, support=_support(total),
                angles={key: _summary(v) for key, v in buckets.items()})


def _support(s):
    return dict(sums=dict(s), coverage=_ratio(s['mass_used'], s['mass_all']),
                repeated3=_ratio(s['mass3'], s['mass_all']),
                repeated5=_ratio(s['mass5'], s['mass_all']),
                coherence=_ratio(s['resultant'], s['grad']),
                sign_rms_reference=_ratio(s['sign_rms'], s['grad']))


def _summary(s):
    return dict(sums=dict(s), coverage=_ratio(s['weight'], s['available']),
                cosine=_ratio(s['dot'], s['weight']),
                null=_ratio(s['mismatch'], s['weight']),
                excess=_ratio(s['dot'] - s['mismatch'], s['weight']),
                negative=_ratio(s['conflict'], s['weight']))


def evaluate(tag, group, frames):
    """Mass cutoffs are effective pixel weights, not counts of sensor pixels."""
    rows = [_frame(*f) for f in frames]
    times = [r[0] for r in rows]
    assert times and times == sorted(set(times))
    return dict(actor=tag, group=group, times=times,
                dc=_channel({r[0]: r[1] for r in rows}, 1.0),
                detail=_channel({r[0]: r[2] for r in rows}, 0.1))


def aggregate(rows):
    """Pool support and cosines explicitly by summing their denominators."""
    assert rows and len({(r['actor'], r['group']) for r in rows}) == len(rows)
    def combine(items):
        c = Counter()
        for item in items:
            c.update(item['sums'])
        return c
    out = dict(n_views=sum(len(r['times']) for r in rows), n_groups=len(rows))
    for key in ['dc', 'detail']:
        vals = [r[key] for r in rows]
        assert len({v['threshold'] for v in vals}) == 1
        out[key] = dict(threshold=vals[0]['threshold'],
                        support=_support(combine(v['support'] for v in vals)),
                        angles={k: _summary(combine(v['angles'][k] for v in vals))
                                for k in vals[0]['angles']})
    return out
