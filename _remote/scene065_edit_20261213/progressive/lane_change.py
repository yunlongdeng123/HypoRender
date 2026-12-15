"""CPU-only scene-065 steering probes and right-lane queue entry, all logged actors retained.

Run python -B lane_change.py [--check]. The 199 samples are map-frame edits,
not render receipts. Apply to the rig base at the rear axle, never to each
exposure about its own centre. Tests also cover partial change and rejection.
"""
import argparse
import gzip
import json

import numpy as np
from numpy.polynomial import Polynomial as Poly
from scipy.interpolate import PPoly
import shapely as sh

from lateral_cases import catalog, geo as g
from schedule import CHECKS, require, sha

OUT = CHECKS.parent / "gpu/checks/tri_lane_change.json"
ROAD_SHA = "70300e15da49acab939045c3a5f65636e157cd6a42342301eaafa34344f96136"
BINS = 20
# Engineering review limits for this experiment, not policy or road standards.
LIMITS = dict(fore_aft_m=2., separation_m=.40, max_centre_error_m=.25,
              accel_long=3.5, accel_lat=2., jerk_long=4., jerk_lat=4.,
              yaw_rate_rad_s=.45, curvature_inv_m=.16)
STEPS = (0.25, 0.50)
# Septic smoothstep. First through third derivatives vanish at both ends.
H = Poly([0., 0., 0., 0., 35., -84., 70., -20.])
BELL = Poly([0., 4., -4.])**4
U = Poly([0., 1.])


def f(x):
    return round(float(x), 7)


def ranges(mask):
    events = np.diff(np.r_[0, mask, 0].astype(int))
    return np.c_[np.where(events == 1)[0], np.where(events == -1)[0]-1].tolist()


class Map:
    """Fixed forward and right axes through the original ego centre at raw160."""
    def __init__(self):
        _, self.catalog_sha = catalog()
        self.src = g.source()
        self.t = (np.array(self.src["stamps"])-self.src["stamps"][0])*1e-6
        require(np.max(abs(np.diff(self.t)-.1)) < .001, "Scene clock")
        self.ego = self.src["ego"]
        self.names = self.src["names"]
        self.origin = self.ego[160, :2]
        self.yaw = self.ego[160, 2]
        c, s = g.unit(self.yaw)
        self.axes = np.array([[c, s], [s, -c]])
        data = g.DATA / "physics"
        path = data / "known_road.wkb"
        require(sha(path) == ROAD_SHA, "Changed road mask")
        road = sh.from_wkb(path.read_bytes())
        self.road = road.intersection(sh.box(*(self.origin-[85, 14]), *(self.origin+[15, 14])))
        require(self.road.is_valid, "Road geometry")
        sh.prepare(self.road)
        logs = json.loads(gzip.decompress((data / "map_tracks.json.gz").read_bytes()))
        records = {x["id"]: x for x in logs["features"]}
        self.lines = {}
        self.xy = {}
        for k in ("182", "186", "184", "190", "26", "31", "34", "35", "46"):
            kind = "lane" if "lane" in records[k] else "road_edge" if k == "26" else "road_line"
            points = np.array([[p["x"], p["y"]] for p in records[k][kind]["polyline"]])
            self.lines[k] = sh.LineString(points)
            self.xy[k] = self.local(points)
        a, b = (records[k]["lane"] for k in ("182", "186"))
        for lane, side, neighbor in ((a, "right", "186"), (b, "left", "182")):
            require(any(x["feature_id"] == neighbor and any(
                    bd["boundary_feature_id"] == "46" and bd["boundary_type"] == "TYPE_BROKEN_SINGLE_WHITE"
                    for bd in x["boundaries"]) for x in lane[side+"_neighbors"]), "Lane adjacency")
        require(all(np.all(np.diff(self.xy[k][:, 0]) > 0) for k in ("182", "186", "46", "35"))
                and records["46"]["road_line"]["type"] == "TYPE_BROKEN_SINGLE_WHITE"
                and records["34"]["road_line"]["type"] == "TYPE_SOLID_SINGLE_WHITE"
                and records["190"]["lane"]["exit_lanes"] == ["184"], "Changed road topology")
        self.rig = np.array([fr["ego"] for fr in logs["frames"]])
        self.rig[:, :3, 3] += np.array([fr["map_offset"] for fr in logs["frames"]])
        self.rear = self.local(self.rig[:, :2, 3])
        self.obs = self.src["boxes"]
        self.traffic = self.boxes(self.obs)
        pts = self.xy["186"]
        x, y = pts[(pts[:, 0] > -53.) & (pts[:, 0] < -22.)].T
        self.target = Poly(np.polynomial.polynomial.polyfit(x, y, 1))
        self.fit_error = np.max(abs(self.target(x)-y))
        require(self.fit_error < .004, "Target tangent approximation")
        # The road mesh has zero-width seams where two independent lane
        # polygons follow line 46. Only removable interior rings strictly
        # inside its 1 micrometre band, never change the outer boundary.
        band = self.lines["46"].buffer(1.e-6)
        holes = [sh.Polygon(ring) for part in self.road.geoms for ring in part.interiors]
        seams = [hole for hole in holes if hole.area < 1.e-6 and band.covers(hole)]
        self.seams = sh.union_all(seams)
        self.support = self.road.union(self.seams)
        require(self.support.is_valid and self.support.covers(self.road)
                and band.covers(self.support.difference(self.road)), "Expanded road mask")
        sh.prepare(self.support)

    def local(self, xy):
        return (xy - self.origin) @ self.axes

    def boxes(self, obs):
        out = obs.copy()
        out[..., :2] = self.local(obs[..., :2])
        out[..., 2] = self.yaw - obs[..., 2]
        return out

    def lateral(self, lane, station):
        x, y = self.xy[lane].T
        require(np.all((x[0] <= station) & (station <= x[-1])), "Beyond lane extent")
        return np.interp(station, x, y)

    def control(self, rear, angle):
        """Rear-axle XY and clockwise heading in fixed local coordinates."""
        d = self.yaw - angle - self.ego[:, 2]
        c, s = g.unit(d).T
        rot = np.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
        T = self.rig.copy()
        T[:, :2, 3] = self.origin + rear @ self.axes.T
        T[:, :2, :3] = rot @ T[:, :2, :3]
        delta = T @ np.linalg.inv(self.rig)
        cams = self.src["poses"]
        moved = delta[:, None] @ cams
        extr = lambda rig: np.linalg.inv(rig[:, 1:2]) @ rig
        err = float(np.max(abs(extr(cams)-extr(moved))))
        require(err < 1.e-8, "Rig extrinsics changed")
        ego = self.ego.copy()
        ego[:, :2] = (T @ [1.458, 0., .9, 1.])[:, :2]
        ego[:, 2] += d
        return ego, T[:, :3, 3] - self.rig[:, :3, 3], d, err


def speed_profile(s0, restart=4.65, peak=3.59):
    """Piecewise-linear acceleration. No retiming or reordering of other tracks."""
    initial, a0, brake, slope, creep = 12.37, 1.35, 3.396, 3.7, .115
    ramp = (brake-a0)/slope
    hold = (initial-creep-ramp*(brake+a0)/2-brake**2/(2*slope))/brake
    valley = ramp+hold+brake/slope
    high, stop = 7.2, 10.9
    knots = np.array([0., ramp, ramp+hold, valley, restart, (restart+high)/2, high,
                      (high+stop)/2, stop, 20.])
    a = np.array([-a0, -brake, -brake, 0., 0., 2*(peak-creep)/(high-restart), 0.,
                  -2*peak/(stop-high), 0., 0.])
    require(np.min(np.diff(knots)) > 0, "Speed phase order")
    speed = PPoly(np.vstack((np.diff(a)/np.diff(knots), a[:-1])), knots).antiderivative()
    speed.c[-1] += initial
    position = speed.antiderivative()
    position.c[-1] += s0
    return position


class QueueEntry:
    """Rear-axle path r(s) in metres. Heading equals its tangent even at rest."""
    def __init__(self, m, restart=4.65, peak=3.59, span=13.16, bias=.236):
        s0, y0 = m.rear[0]
        self.station = speed_profile(s0, restart, peak)
        self.end = float(self.station(11.))
        self.span = span
        self.bias = bias
        self.begin = self.end-span
        phase = (self.begin-s0)/24.
        require(phase > 0, "Invalid longitudinal profile")
        # Approach from the unmodified first heading. 0.48 m pre-positioning.
        self.angle0 = m.yaw - m.ego[0, 2]
        self.source = Poly([y0-s0*np.tan(self.angle0), np.tan(self.angle0)])
        self.dest = m.target-bias
        self.s0 = s0
        # The pre-positioning and steering curves can overlap. Compose in
        # local polynomial coordinates to avoid loss from large map offsets.
        knots = sorted({s0, s0+24., self.begin, self.end})
        self.curves = []
        for l, r in zip(knots, knots[1:]):
            u = l+U*(r-l)
            approach = self.source(u) + .48*(H((u-s0)/24) if l < s0+24. else 1.)
            w = H((u-self.begin)/span) if l >= self.begin else 0.
            self.curves.append((l, r, approach+(self.dest(u)-approach)*w))

    def eval(self, time):
        x, v, a, j = (self.station(time, i) for i in range(4))
        y = np.stack([self.dest.deriv(k)(x) for k in range(5)])
        for left, right, poly in self.curves:
            use = (left <= x) & (x < right)
            for k in range(5):
                y[k, use] = poly.deriv(k)((x[use]-left)/(right-left))/(right-left)**k
        r, p, q, h, l = y
        theta = np.arctan(p)
        # Analytic derivatives of atan(r') by station and then by time.
        c = 1/(1+p*p)
        d1 = c*q
        d2 = c*h-2*p*c**2*q*q
        d3 = c*l-6*p*c**2*q*h+(6*p*p-2)*c**3*q**3
        rate = d1*v
        dd = d2*v**2+d1*a
        ddd = d3*v**3+3*d2*v*a+d1*j
        axis = g.unit(theta)
        normal = np.stack((-axis[:, 1], axis[:, 0]), 1)
        # Nominal planar body centre is 1.458 m ahead of rear axle.
        accel = np.c_[a, p*a+q*v**2]+1.458*(normal*dd[:, None]-axis*rate[:, None]**2)
        jerk = np.c_[j, p*j+3*q*v*a+h*v**3]+1.458*(normal*(ddd-rate**3)[:, None]
                                                       -axis*(3*rate*dd)[:, None])
        metrics = dict(accel_long=(accel*axis).sum(1), accel_lat=(accel*normal).sum(1),
                       jerk_long=(jerk*axis).sum(1), jerk_lat=(jerk*normal).sum(1),
                       yaw_rate_rad_s=rate, curvature_inv_m=d1*np.sqrt(c))
        return np.c_[x, r], theta, v/np.sqrt(c), metrics

    def comfort(self):
        time = np.arange(0., 19.801, .001)
        _, _, v, metrics = self.eval(time)
        peaks = {k: f(np.max(abs(z))) for k, z in metrics.items()}
        return dict(peak=peaks, peak_time_s={k: f(time[np.argmax(abs(z))]) for k, z in metrics.items()},
                    sample_interval_s=.001, peak_rear_speed_mps=f(v.max()),
                    pass_limits=bool(v.min() > -1.e-8 and all(val <= LIMITS[k] for k, val in peaks.items())))


def probe(m, amplitude=.65):
    """Small steering pulse in station, zero pose derivative through order three at joins."""
    x = m.rear[:, 0]
    u = np.clip((x-x[32]+30.)/60., 0., 1.)
    out = m.rear.copy()
    out[:, 1] += amplitude*BELL(u)
    theta = np.arctan(np.tan(m.yaw-m.ego[:, 2])+amplitude*BELL.deriv()(u)/60.)
    return out, theta

def samples(boxes):
    """Raw poses plus interval midpoints, then a bound on unsampled motion."""
    d = np.diff(boxes, axis=0)
    d[..., 2] = (d[..., 2]+np.pi)%(2*np.pi)-np.pi
    weights = (np.arange(BINS)+.5)/BINS
    middle = boxes[:-1, None] + d[:, None]*weights.reshape((1, BINS)+(1,)*(d.ndim-1))
    loss = (np.linalg.norm(d[..., :2], axis=-1) +
            abs(d[..., 2])*.5*np.linalg.norm(boxes[:-1, ..., 3:], axis=-1))/(2*BINS)
    mid = middle.reshape((-1,)+boxes.shape[1:])
    return np.concatenate((boxes, mid)), np.concatenate((np.zeros(boxes.shape[:-1]),
                                                          np.repeat(loss, BINS, axis=0)))


def constant_velocity_ttc(ego, traffic, time, horizon=3.):
    """Intersection time of moving rectangles with current headings frozen.

    This diagnostic extrapolates a single observed interval. Membership gaps
    produce no predictions. It is separate from clearance under logged motion.
    """
    delta = traffic[..., :2] - ego[:, None, :2]
    p = delta[:-1]
    v = np.diff(delta, axis=0)/np.diff(time)[:, None, None]
    a, b = ego[:-1, None], traffic[:-1]
    begin = np.zeros(p.shape[:-1])
    end = np.full_like(begin, horizon)
    for body in (a, b):
        for phi in (body[..., 2], body[..., 2]+np.pi/2):
            u = g.unit(phi)
            d, rate = (p*u).sum(-1), (v*u).sum(-1)
            radius = sum((np.abs(g.unit(obj[..., 2]-phi))*obj[..., 3:5]).sum(-1)/2 for obj in (a,b))
            still = abs(rate) < 1.e-8
            denom = np.where(still, 1., rate)
            t0, t1 = (-radius-d)/denom, (radius-d)/denom
            lo = np.where(still, np.where(abs(d) <= radius, 0., np.inf), np.minimum(t0, t1))
            hi = np.where(still, horizon, np.maximum(t0, t1))
            begin, end = np.maximum(begin, lo), np.minimum(end, hi)
    return np.where((begin <= end) & np.isfinite(v).all(-1), begin, np.inf)


def actor_gaps(m, ego):
    """All observed boxes and adjacent intervals, with no padding of missing tracks."""
    valid = np.isfinite(m.obs[..., 0])
    adj = valid[:-1] & valid[1:]
    margin = g.sat(ego[:, None], m.obs)
    continuous, _ = g.swept(ego[:, None], m.obs, BINS)
    require(np.isfinite(margin[valid]).all() and np.isfinite(continuous[adj]).all(), "Invalid SAT")
    i, j = np.unravel_index(np.nanargmin(continuous), continuous.shape)
    # Separate along-road test: reserve 2 m front/back whenever lateral
    # projections overlap. Include each sub-interval's maximum corner travel.
    a, ra = samples(m.boxes(ego)[:, None, :])
    b, rb = samples(m.traffic)
    def radius(box):
        c = np.abs(g.unit(box[..., 2]))
        return (box[..., 3, None]*c+box[..., 4, None]*c[..., ::-1])/2
    xy = b[..., :2] - a[..., :2]
    gap = abs(xy)-radius(a)-radius(b)-(ra+rb)[..., None]
    use = (gap[..., 1] <= 0) & np.isfinite(gap[..., 0])
    fore = np.where(use & (xy[..., 0] > 0), gap[..., 0], np.inf)
    aft = np.where(use & (xy[..., 0] <= 0), gap[..., 0], np.inf)
    def nearest(v):
        q, k = np.unravel_index(v.argmin(), v.shape)
        return dict(m=f(v[q, k]), actor=m.names[k], raw=f(q if q < g.N else (q-g.N+.5)/BINS))
    actors = {}
    near = {}
    cv = constant_velocity_ttc(ego, m.obs, m.t)
    projected = {name: dict(s=f(cv[:, k].min()), at_raw=int(cv[:, k].argmin()),
                             possible_contact_for_start_raw=ranges(np.isfinite(cv[:, k])))
                 for k, name in enumerate(m.names) if np.isfinite(cv[:, k]).any()}
    report = ("a0", "a3", "a4", "a5", "a6", "a9", "a16", "a17", "a28")
    for k, name in enumerate(m.names):
        low = min(np.nanmin(margin[:, k]), np.min(continuous[:, k], where=adj[:, k], initial=np.inf))
        if low < 3:
            near[name] = dict(sat_lower_m=f(low), raw_below_3m=ranges(margin[:, k] < 3),
                              interval_starts_below_3m=ranges(continuous[:, k] < 3))
    for name in report:
        k = m.names.index(name)
        # Constant-current-closing-rate diagnostic only, on native observed intervals.
        headway = gap[:g.N, k, 0]
        closing = -np.diff(headway)/np.diff(m.t)
        ttc = np.divide(headway[:-1], closing, out=np.full(g.N-1, np.inf),
                        where=use[:g.N-1, k] & adj[:, k] & (closing > .2) & (headway[:-1] > 0))
        peak = int(ttc.argmin())
        actors[name] = dict(observed_raw=ranges(valid[:, k]), lateral_overlap_raw=ranges(use[:g.N, k]),
                            swept_lower_m=f(np.nanmin(continuous[:, k])),
                            limiting_interval_start=int(np.nanargmin(continuous[:, k])),
                            final_forward_station_m=f(xy[g.N-1, k, 0]),
                            final_longitudinal_gap_m=f(gap[g.N-1, k, 0]),
                            min_closing_ttc=(dict(s=f(ttc[peak]), raw=peak, gap_m=f(headway[peak]),
                                                closing_mps=f(closing[peak])) if np.isfinite(ttc[peak]) else None))
    checks = dict(raw_box_pairs=int(valid.sum()), adjacent_box_pairs=int(adj.sum()),
                  raw_min_m=f(np.nanmin(margin)), swept_lower_m=f(continuous[i, j]),
                  limiting_pair=m.names[j], interval_start=int(i), fore=nearest(fore), aft=nearest(aft),
                  raw_contact=ranges(np.any(margin <= 0, axis=1)),
                  uncertified_intervals=int(np.sum(np.any(continuous <= 0, 1))), actors=actors,
                  all_pairs_below_3m=near, constant_velocity_2d_3s=projected)
    checks["pass_limits"] = bool(min(np.nanmin(margin), np.nanmin(continuous)) >= LIMITS["separation_m"]
                                 and min(fore.min(), aft.min()) >= LIMITS["fore_aft_m"])
    return checks, np.nanmin(margin, axis=1)


def footprint(ego):
    axis = g.unit(ego[:, 2])
    normal = np.stack([-axis[:, 1], axis[:, 0]], axis=-1)
    dx, dy = axis*ego[:, 3:4]/2, normal*ego[:, 4:5]/2
    corners = np.stack((dx+dy, dx-dy, -dx-dy, -dx+dy), axis=1)
    return sh.polygons(ego[:, None, :2]+corners)


def road_audit(m, ego, merge):
    boxes, motion = samples(ego)
    polygons = footprint(boxes)
    exact = sh.covers(m.road, polygons)
    missing = sh.difference(polygons[~exact], m.road)
    covered = sh.covers(m.support, polygons)
    road = sh.distance(polygons, m.support.boundary)-motion
    max_missing = float(np.max(sh.area(missing), initial=0))
    edges = {k: f(np.min(sh.distance(polygons, m.lines[k])-motion)) for k in ("26","31","34","35")}
    separator = sh.distance(polygons, m.lines["46"])
    crosses = ranges(separator[:g.N] < 1.e-8)
    possible = ranges(np.any(((separator-motion)[g.N:] <= 0).reshape((-1, BINS)), 1))
    xy = m.local(ego[:, :2])
    signed = xy[:, 1]-m.lateral("46", xy[:, 0])
    target = "186" if merge else "182"
    final = xy[-1, 1]-m.lateral(target, xy[-1, 0])
    towards = ranges(signed > 0.)
    # Entire body must remain beyond the divider after completing the turn.
    if merge:
        crossing = (len(crosses) == len(possible) == len(towards) == 1 and
                    towards[0][1] == g.N-1 and crosses[0][0] < towards[0][0] < crosses[0][1] < g.N-1 and
                    abs(final) <= LIMITS["max_centre_error_m"])
    else:
        crossing = not crosses and not towards and not possible and (separator-motion).min() > 0
    return dict(raw_wkb_exact=bool(exact.all()), raw_wkb_uncovered_raw=ranges(~exact[:g.N]),
                raw_wkb_sweep_min_m=(f((sh.distance(polygons, m.road.boundary)-motion).min())
                                     if exact.all() else None),
                raw_wkb_max_outside_area_m2=max_missing, raw_wkb_uncovered_samples=int((~exact).sum()),
                seam_adjusted_covers_all=bool(covered.all()), checks=len(boxes), road_lower_m=f(road.min()),
                outer_marking_lower_m=edges, divider_raw=crosses, possible_contact_interval_start=possible,
                divider_time_s=[[f(m.t[i]), f(m.t[j])] for i,j in crosses],
                divider_lower_m=f((separator-motion).min()) if not merge else None,
                target_side_raw=towards, landing_lane=target, landing_lateral_error_m=f(final),
                pass_limits=bool(crossing and covered.all() and max_missing < 1.e-6
                                 and road.min() > 0 and min(edges.values()) > 0))


def dense_dynamics(t, centers, angles):
    """Diagnostic difference stencil on the actual raw timestamps."""
    deriv = lambda x: np.gradient(x, t, axis=0, edge_order=2)
    v = deriv(centers)
    a = deriv(v)
    j = deriv(a)
    front = g.unit(angles)
    right = np.stack((front[:, 1], -front[:, 0]), 1)
    peak = lambda val: f(np.max(abs(val)))
    return dict(accel_long=peak((a*front).sum(1)), accel_lat=peak((a*right).sum(1)),
                jerk_long=peak((j*front).sum(1)), jerk_lat=peak((j*right).sum(1)),
                yaw_rate_rad_s=peak(deriv(angles)))


def profile(m, path=None, amplitude=.65):
    merge = path is not None
    if merge:
        rear, theta, _, _ = path.eval(m.t)
    else:
        rear, theta = probe(m, amplitude)
    ego, shift, yaw, rig_err = m.control(rear, theta)
    require(np.max(abs(shift[0])) < 1.e-7 and abs(yaw[0]) < 1.e-7, "Changed initial pose")
    road = road_audit(m, ego, merge)
    col, minima = actor_gaps(m, ego)
    diff = ego[:, :2]-m.ego[:, :2]
    dynamic = dense_dynamics(m.t, ego[:, :2], ego[:, 2])
    if merge:
        comfort = path.comfort()
    else:
        # Raw log contains odometry quantisation. Report it separately, and
        # gate the additive steering signal in the original body frame.
        extra = dense_dynamics(m.t, diff, m.ego[:, 2])
        extra["yaw_rate_rad_s"] = f(np.max(abs(np.gradient(yaw, m.t, edge_order=2))))
        comfort = dict(peak_edit_only=extra, pass_limits=all(v <= LIMITS[k] for k, v in extra.items()))
    forward, lateral = (shift[:, :2] @ m.axes).T
    speed = np.linalg.norm(np.gradient(rear, m.t, axis=0, edge_order=2), axis=1)
    raw_pass = all(dynamic[k] <= LIMITS[k] for k in dynamic)
    comfort["raw_finite_difference_pass"] = raw_pass
    if merge:
        comfort["pass_limits"] = comfort["pass_limits"] and raw_pass
    motion = dict(peak_abs_yaw_edit_deg=f(np.rad2deg(abs(yaw).max())),
                  peak_yaw_raw=int(np.argmax(abs(yaw))),
                  heading_span_deg=f(np.ptp(np.rad2deg(ego[:, 2]))),
                  peak_rear_speed_mps=f(speed.max()),
                  peak_rear_speed_raw=int(speed.argmax()),
                  final_rear_edit_forward_right_m=[f(forward[-1]), f(lateral[-1])],
                  peak_rear_edit_right_m=f(lateral.max()), peak_right_raw=int(lateral.argmax()),
                  raw_finite_difference_peak=dynamic)
    rows = [dict(raw=i, timestamp_us=m.src["stamps"][i],
                 ego_delta_map_m=shift[i].round(10).tolist(), ego_delta_yaw_rad=round(float(yaw[i]), 12),
                 ego_center_xy_m=ego[i, :2].round(8).tolist(), ego_yaw_rad=round(float(ego[i, 2]), 12),
                 rear_speed_mps=f(speed[i]), min_sat_m=f(minima[i])) for i in range(g.N)]
    warnings = dict(projected_contact_2d=list(col["constant_velocity_2d_3s"]),
                    closing_1d_below_2s=[k for k, r in col["actors"].items()
                                         if r["min_closing_ttc"] and r["min_closing_ttc"]["s"] < 2.],
                    separation_below_1m=[k for k, r in col["all_pairs_below_3m"].items()
                                          if r["sat_lower_m"] < 1.],
                    marking_below_10cm=[k for k, z in road["outer_marking_lower_m"].items() if z < .1]
                                         + (["46"] if not merge and road["divider_lower_m"] < .1 else []),
                    strict_road_has_holes=not road["raw_wkb_exact"], raw_comfort_exceeded=not raw_pass)
    return dict(role="yield_brake_and_right_lane_change" if merge else "in_lane_steering_pulse",
                review=warnings, closed_loop_approved=False, actor_response_simulated=False,
                geometry_pass=bool(col["pass_limits"] and road["pass_limits"]),
                probe_pass=bool(col["pass_limits"] and road["pass_limits"] and comfort["pass_limits"]),
                rig_relative_transform_max_error=rig_err, motion=motion, road=road, collision=col,
                comfort=comfort, rows=rows)

def slot_evidence(m):
    """Measure local intervals for a lane-aligned body, independent of the plan."""
    x, y = m.boxes(m.ego)[:, :2].T
    q = m.ego.copy()
    q[:, :2] = m.origin+np.c_[x, m.lateral("186", x)] @ m.axes.T
    q[:, 2] = m.yaw-np.arctan(m.target.coef[1])
    margins = g.sat(q[:, None], m.obs)
    close = {k: ranges(margins[:, j] <= 0) for j, k in enumerate(m.names) if np.any(margins[:, j] <= 0)}
    slots = {}
    for front, rear in (("a3", "a17"), ("a17", "a28"), ("a28", "a16")):
        def bumper(k, sign):
            b = m.traffic[:, m.names.index(k)]
            return b[:, 0]+sign*(np.abs(g.unit(b[:, 2]))*b[:, 3:5]).sum(1)/2
        upper = bumper(front, -1)-q[:, 3]/2-LIMITS["fore_aft_m"]
        lower = bumper(rear, 1)+q[:, 3]/2+LIMITS["fore_aft_m"]
        spare = upper-lower
        slots[front+"_"+rear] = dict(observed=ranges(np.isfinite(spare)),
            two_gap_fit_raw=ranges(spare >= 0),
            final_residual_after_car_m=f(spare[-1]+2*LIMITS["fore_aft_m"]),
            final_station_bounds_m=[f(lower[-1]), f(upper[-1])] if spare[-1] >= 0 else None)
    return dict(static_target_at_logged_station_contacts=close, slots=slots,
                scope="1D room with front and rear reserves, before other traffic and transition checks")


def sensitivity(m):
    """Keep peak speed, steering law and traffic fixed. Only vary restart time."""
    trials = []
    for start in (4.4, 4.5, 4.55, 4.6, 4.65, 4.7, 4.8, 4.9):
        branch = profile(m, QueueEntry(m, restart=start))
        c, d, road = branch["collision"], branch["comfort"], branch["road"]
        trials.append(dict(restart_s=start, front_m=c["fore"]["m"], rear_m=c["aft"]["m"],
                           swept_m=c["swept_lower_m"], road=road["pass_limits"],
                           lat_jerk_mps3=d["peak"]["jerk_lat"], comfort=d["pass_limits"],
                           divider_raw=road["divider_raw"], passed=branch["probe_pass"]))
    rejected = profile(m, amplitude=.70)
    return dict(restart_grid=trials, tested_pass_s=[row["restart_s"] for row in trials if row["passed"]],
                probe_right070=dict(in_lane_pass=rejected["probe_pass"],
                                    divider_raw=rejected["road"]["divider_raw"],
                                    centre_over=rejected["road"]["target_side_raw"]))


def build():
    m = Map()
    path = QueueEntry(m)
    result = {"right060": profile(m, amplitude=.60), "right065": profile(m), "right_merge": profile(m, path)}
    return dict(schema="scene065.lane_change.v1", checkpoint=g.MODEL, scene="waymo-val-065",
                frames=g.N, tracks_sha256=g.TRACK_SHA, views_sha256=g.VIEWS_SHA,
                catalog_sha256=m.catalog_sha, road_sha256=ROAD_SHA, existing_in_lane_m=list(STEPS),
                other_actors_resimulated=False, removed_actors=[], raw_clock="unaltered",
                physical_source="map_tracks, known_road, physical rear axle and candidate catalog",
                state_scope="offline counterfactual against observed traffic, no actor response, no imputation",
                rig_rule="add XYZ to map rear axle; left multiply attitude by Rz(delta_yaw); "
                         "left multiply each map camera by T_new_ego @ inv(T_logged_ego)",
                limits=LIMITS, static_landing_screen=slot_evidence(m), sensitivity=sensitivity(m),
                control=dict(steering_probe="r(s) += A [4u(1-u)]^4, span 60m, peak raw032, heading from slope",
                             merge="rear axle s(t) from continuous acceleration, r(s) septic smoothstep, tangent yaw",
                             station_speed_knots_s=path.station.x.round(9).tolist(),
                             acceleration_knots_mps2=path.station(path.station.x,2).round(8).tolist(),
                             restart_s=4.65, stop_s=10.9, steering_span_m=path.span,
                             final_bias_left_m=path.bias),
                map=dict(origin=m.origin.tolist(), forward_yaw_rad=float(m.yaw),
                         axes="station forward, lateral right, raw160 unedited ego",
                         from_lane=182, right_lane=186, shared_broken_white=46, outer_broken_white=35,
                         left_fork=[190,184], left_solid_white=34, target_fit_error_m=f(m.fit_error),
                         station_right_m={k:[[z, f(m.lateral(k,z))] for z in (-65,-45,-35,-30,-10,0)]
                                          for k in ("182","46","186","35")}),
                verification=dict(method="SAT and complete oriented footprint against lane markings and road",
                    intervals="adjacent observed poses only, linear centre XY, shortest yaw, per-bin motion bound",
                    bins=BINS, seam="fill only interior holes under 1e-6 m2 within 1e-6 m of divider 46",
                    seam_area_m2=float(m.seams.area), raw_checks="199 per branch",
                    comfort="merge analytic planar centre at 1 ms, pulse additive centre only. Full raw differences separate",
                    ttc="1D closing rate of along-road edges while laterally overlapping, >0.2 m/s. "
                        "2D frozen yaw and constant XY velocity extrapolated for 3s from adjacent observed frames",
                    marking="map polylines only, no painted width. Exact WKB and numerical seam policy reported separately",
                    approval="CPU geometry probes only, no rendering or closed-loop approval"),
                raw_log_finite_difference_peak=dense_dynamics(m.t, m.ego[:, :2], m.ego[:, 2]),
                branches=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build()
    payload = (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    if not args.check:
        OUT.write_bytes(payload)
    require(OUT.read_bytes() == payload, "Outdated lane-change receipt")
    print(sha(OUT), len(payload))
    for k, plan in data["branches"].items():
        print(k, "geometry", plan["geometry_pass"], "probe", plan["probe_pass"],
              "yaw", plan["motion"]["peak_yaw_raw"], "swept", plan["collision"]["swept_lower_m"])


if __name__ == "__main__":
    main()


