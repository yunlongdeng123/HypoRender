"""Independent continuous-time BEV box audit for scene-065 (CPU only).

No model outputs, renderer, original SAT code or sampled contact flags are read.
A roll-out starts at raw000. Frames preserve the full physical actor roster.
"""
from math import cos, sin, hypot, remainder, pi, isfinite
from shapely.geometry import Polygon

# A bracket is expressed in fractions of a single ~0.1 s step.
TIME_TOL = 1e-6
MIN_TOL_M = 0.0005
ROUND_M = 1e-10
TARGET = ('a17', 'ego')


def _motion(start, end, dim):
    x0, y0, theta = map(float, start[:3])
    x1, y1, end_theta = map(float, end[:3])
    a, b = float(dim[0]) * .5, float(dim[1]) * .5
    if min(a, b) <= 0 or not all(map(isfinite, (x0, y0, theta, x1, y1, end_theta, a, b))):
        raise ValueError("Invalid center, yaw or box dimensions")
    return (x0, y0, theta, x1-x0, y1-y0, remainder(end_theta-theta, 2*pi),
            a, b, hypot(a, b))


def _corners(m, x, y, u):
    angle = m[2] + m[5]*u
    c, s = cos(angle), sin(angle)
    dx, dy = m[6]*c, m[6]*s
    lx, ly = -m[7]*s, m[7]*c
    return Polygon(((x+dx+lx, y+dy+ly), (x-dx+lx, y-dy+ly),
                    (x-dx-lx, y-dy-ly), (x+dx-lx, y+dy-ly)))


def _interval(a, b, born, target, best):
    # Cancel common translation. Both centers move linearly. Yaw takes the
    # shortest angular arc. Footprints use the step's ending dimensions.
    dx, dy = b[0]-a[0], b[1]-a[1]
    vx, vy = b[3]-a[3], b[4]-a[4]
    speed = hypot(vx, vy)
    bound = hypot(dx+.5*vx, dy+.5*vy) - .5*speed - a[8] - b[8]
    if bound > ROUND_M and (not target or bound >= best):
        return None, best, None, 0

    calls = 0
    arg = None

    def distance(u):
        nonlocal best, arg, calls
        calls += 1
        p, q = _corners(a, 0., 0., u), _corners(b, dx+u*vx, dy+u*vy, u)
        d = float(p.distance(q))
        if target and d < best:
            best, arg = d, u
        return d

    # An actor newly observed in the physical record is tested only at that
    # instant. Never infer a path before it was first seen.
    end = distance(1.)
    if born:
        return 1. if end == 0. else None, best, arg, calls

    # Distance between sets changes at most by the relative displacement
    # plus the two corner arc lengths. This also covers a brief intersection
    # between two clear endpoints and makes the min-clearance bound explicit.
    lipschitz = speed + abs(a[5])*a[8] + abs(b[5])*b[8]
    stack = [(0., 1., distance(0.), end)]
    while stack:
        x, y, left, right = stack.pop()
        if left == 0.:
            return x, 0. if target else best, x if target else arg, calls
        span = y-x
        lower = (left + right - span*lipschitz)*.5
        if lower > ROUND_M and (not target or lower >= best - MIN_TOL_M):
            continue
        if span <= TIME_TOL and right == 0.:
            return y, 0. if target else best, y if target else arg, calls
        if span < 1e-12:
            raise ArithmeticError("Near tangency unresolved at machine precision")
        mid = (x+y)*.5
        center = distance(mid)
        if center > 0.:
            stack.append((mid, y, center, right))
        stack.append((x, mid, left, center))
    return None, best, arg, calls


def audit(sc, worlds, interested):
    """Check unordered pairs touching interested, plus ego/a17 distance.

    The first hit is for the selected pairs only. Other log-log overlaps
    cannot mask that hit. The minimum is over the entire supplied sequence,
    with a 0.5 mm absolute tolerance. Time fractions interpolate raw i-1 to i.
    """
    selected = set(interested)
    if not selected or not 0 < len(worlds) <= len(sc.log):
        raise ValueError("Supply a nonempty prefix and at least one actor")
    first, when, best = None, None, float('inf')
    prev = {}
    pairs = calls = 0
    for i, row in enumerate(worlds):
        if set(row) != set(sc.log[i]) or not set(TARGET) <= row.keys():
            raise ValueError(f"Actor roster mismatch at raw{i:03d}")
        motion = {k: _motion(prev.get(k, v), v, sc.dims[i][k]) for k, v in row.items()}
        candidates = {tuple(sorted((a, b))) for a in selected.intersection(row)
                      for b in row if b != a}
        pairs += len(candidates)
        for a, b in sorted(candidates | {TARGET}):
            target = (a, b) == TARGET
            if not target and first is not None and i > first['raw']:
                continue
            u, minimum, arg, n = _interval(motion[a], motion[b], a not in prev or b not in prev,
                                           target, best)
            calls += n
            if arg is not None and minimum < best:
                best, when = minimum, dict(raw=i, fraction=arg)
            if u is not None and (a, b) in candidates:
                if first is None or (i, u) < (first['raw'], first['fraction']):
                    first = dict(raw=i, pair=[a, b], fraction=u)
        prev = row
    return dict(first=first, min_ego_a17_m=best, min_ego_a17_at=when,
                clearance_tol_m=MIN_TOL_M, time_tol_fraction=TIME_TOL,
                roster_pair_steps=pairs, geos_distances=calls)
