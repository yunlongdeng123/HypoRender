"""Budget-matched contrast rankings. Every input is restricted to fitting views.

For a temporal block j, G_j sums the three-channel contrast gradients and
V_j sums contrast support after removing DC. Use the same unit ridge as the
color probe. The one-point diagonal update u_j = G_j/(1+V_j) is evaluated in
the other block k by its predicted reduction 2<G_k,u_j> - V_k ||u_j||².
The robust score is the lesser of the two directional reductions. This is a
local quadratic surrogate, not an image score or a fit on evaluation frames.
"""
import numpy as np


def choose(raw, grad, support, size):
    """Return four equally sized arrays of selected point indices.

    Split by distinct fitting timestamps, giving the first block the extra
    timestamp if odd. Simultaneous views stay together. A single timestamp
    supplies no transfer evidence, so robust falls back to energy. When no
    point reaches total contrast support 0.1, all four arrays are empty.
    """
    t = np.asarray(raw)
    g = np.asarray(grad, dtype=np.float64)
    v = np.asarray(support, dtype=np.float64)
    s = np.asarray(size, dtype=np.float64)
    if (t.ndim != 1 or s.ndim != 1 or g.shape != (t.size, s.size, 3)
            or v.shape != (t.size, s.size)):
        raise ValueError("Expected T timestamps, TxNx3 gradients, TxN support and N sizes")
    if not all(np.isfinite(x).all() for x in (t, g, v, s)):
        raise ValueError("Nonfinite ranking input")
    if (t[1:] < t[:-1]).any() or (v < 0).any() or (s < 0).any():
        raise ValueError("Require sorted fitting times and nonnegative support and size")
    # Common scaling only for inputs far beyond image units. Keep the unit
    # ridge in original units. No per-point normalization of gradient size.
    with np.errstate(under='ignore'):
        peak = np.abs(g).max(initial=0.)
        if peak > 1e20:
            g = g / peak
        ridge = min(1., 1e100 / max(1., v.max(initial=0.)))
        if ridge < 1.:
            v = v * ridge
        mass = v.sum(axis=0)
        eligible = np.flatnonzero(mass >= 0.1 * ridge)
        budget = max(1, len(eligible) // 4) if eligible.size else 0

        def top(score):
            return eligible[np.argsort(-score[eligible], kind='stable')[:budget]]

        energy = (g ** 2).sum(axis=(0, 2))
        cross = (g.sum(axis=0) ** 2).sum(axis=1) - energy
        out = dict(large=top(s), energy=top(energy / (mass + ridge)),
                   cross=top(cross / (mass + ridge)))
        times = np.unique(t)
        if times.size < 2 or budget == 0:
            out['robust'] = out['energy'].copy()
            return out
        cut = np.searchsorted(t, times[(times.size + 1) // 2])
        ga, gb = g[:cut].sum(axis=0), g[cut:].sum(axis=0)
        va, vb = v[:cut].sum(axis=0), v[cut:].sum(axis=0)

        def gain(src, src_mass, dst, dst_mass):
            u = src * (ridge / (ridge + src_mass))[:, None]
            return 2 * ridge * (u * dst).sum(axis=1) - dst_mass * (u ** 2).sum(axis=1)

        out['robust'] = top(np.minimum(gain(ga, va, gb, vb), gain(gb, vb, ga, va)))
    return out
