"""Right lane-entry sensitivity study, scene-065, same clock and observed actors.

python -B lane_search.py [--check]
All physical controls remain local. No image, new rendering or actor response.
The LP is a proposal generator. Its linearized envelopes do not pass a route.
All solutions go back through lane_change.profile and the recorded checks.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, PPoly
from scipy.optimize import linprog

import lane_change as lane
from schedule import require, sha

OUT = lane.OUT.with_name("tri_lane_search.json")
SOURCE = "3fddfb258c2463b385f60a5ae0fd70f9655f1d6ec2af610e73395e2a99097ccf"
WHEELBASE = 2.8  # StreetWorld simulation geometry, not physical steering telemetry.
ROLLOUT = Path(__file__).resolve().parents[2]/"streetworld_iteration_20261212/visual/rollout.py"
SAMPLE = np.arange(0., 11.401, .001)
F = lane.f


def speed(m):
    """Unchanged incoming speed, brake, creep and initial jerk from lane_change.
    Relaunch at 4.70 s, peak at 6.85 s. Solve the boost for a fixed final
    station. A separate compact pulse below spreads the final brake.
    """
    initial, a0, brake, slope, creep = 12.37, 1.35, 3.396, 3.7, .115
    restart, pivot, stop, end = 4.70, 6.85, 10.73, -30.32
    b = (brake-a0)/slope
    h = (initial-creep-b*(brake+a0)/2-brake**2/(2*slope))/brake

    def integrate(peak):
        t = np.array([0., b, b+h, b+h+brake/slope, restart, (restart+pivot)/2,
                      pivot, (pivot+stop)/2, stop, 20.])
        a = np.array([-a0, -brake, -brake, 0., 0., 2*(peak-creep)/(pivot-restart), 0.,
                      -2*peak/(stop-pivot), 0., 0.])
        v = PPoly(np.vstack((np.diff(a)/np.diff(t), a[:-1])), t).antiderivative()
        v.c[-1] += initial
        s = v.antiderivative()
        s.c[-1] += m.rear[0,0]
        return s

    reference = 3.59
    boost = reference+2*(end-integrate(reference)(12.))/(stop-restart)
    s = integrate(boost)
    require(abs(s(12.)-end)<1.e-9, "Wrong stop")
    return s


class Candidate(lane.QueueEntry):
    """Minimum peak slope quintic B-spline for a fixed longitudinal profile."""
    def __init__(self, m, landing, amplitude, clear_s):
        self.base = speed(m)
        self.landing = landing
        self.amplitude = amplitude
        self.clear_s = clear_s
        self.end = self.station(15.)
        self.parameters = dict(landing_rear_m=landing, brake_pulse_m=amplitude,
                               clear_by_s=clear_s, arrival_s=11.4)

    def station(self, t, i=0):
        # First three derivatives vanish at both pulse joins.
        return (self.base(t, i) - self.amplitude*lane.BELL.deriv(i)(
                np.clip((t-7.8)/3.6, 0., 1.))/3.6**i)

    def solve(self, m):
        t = np.arange(0., 11.4, .04)
        x, v, a, j = (self.station(t, i) for i in range(4))
        x0 = self.station(0.)
        knots = np.r_[[x0]*6, -62., -57., -52., -49., -46., -44., -43., -42.,
                      np.arange(-41., -31., 1.), -31.4, -31.05, -30.80, -30.64, [self.end]*6]
        n = len(knots)-6
        basis = BSpline(knots,np.eye(n),5)
        r, p, q, h, z = (basis(x,i) for i in range(5))
        A, rhs = [], []

        def add(coeff, b, weight=0.):
            A.append(np.column_stack([coeff, np.broadcast_to(weight,(len(coeff),))]))
            rhs.append(np.broadcast_to(b,(len(coeff),)))

        def bound(coeff,b,weight=0.):
            add(coeff,b,weight)
            add(-coeff,b,weight)

        # Variables are coefficient vector and a bound on |dr/ds|. The
        # kinematic constraints below are linearized about a level lane.
        bound(p,0.,-1.)
        bound(q,.108)
        bound(v[:,None]*h,.17)
        bound((v*v)[:,None]*(q+1.458*h)+a[:,None]*(p+1.458*q),1.62)
        bound((v**3)[:,None]*(h+1.458*z)+(3*v*a)[:,None]*(q+1.458*h)+j[:,None]*(p+1.458*q),3.4)
        bound(v[:,None]*q,.35)
        bound(v[:,None]*p,1.6)
        add(-p,.014)
        initial = t <= 4.25
        bound(p[initial],.029)
        bound(q[initial & (t<=2.65)],.018)
        add(r[initial],.71)
        add(-r,-.175)
        add(r-1.16*p,4.073-.07)
        add(r+4.07*p,m.lateral("35",x+4.07)-1.025-.07)
        # Conservative front/rear corner envelopes while a28 is alongside.
        # A small allowance on the dashed line applies only to proposals.
        lead = m.traffic[:,m.names.index("a28")]
        require(np.isfinite(lead).all(), "a28 is not observed throughout")
        ax = np.interp(t,m.t,lead[:,0])
        ay = np.interp(t,m.t,lead[:,1])
        gap = ax-2.69-x-4.07-.22
        overlap = (gap<2.) & (t<8.)
        upper = np.minimum(m.lateral("46", x+4.07)+np.clip(gap,0.,2.)*.45,
                           ay-1.32-np.clip(.68-np.maximum(gap,0.),0.,.68))
        add(r[overlap]+4.07*p[overlap], upper[overlap]-1.025+.065)
        add(r[overlap]-1.16*p[overlap], upper[overlap]-1.025)
        # Require the near corner out of a0's projected lateral envelope.
        after = (t>=self.clear_s) & (t<10.)
        follower = m.traffic[:,m.names.index("a0")]
        require(np.isfinite(follower[50:]).all() and t[after].min()>=m.t[50], "Missing a0")
        rear_y = np.interp(t[after],m.t[50:],follower[50:,1])
        add(-r[after]+1.16*p[after], -rear_y-2.16)
        # Exact incoming XY heading and proposed near-aligned final heading.
        goal = np.array([m.rear[0,1], np.tan(m.yaw-m.ego[0,2]),0.,0.,self.landing,.01,0.])
        eq = np.stack([basis(b,i) for b in (x0,self.end) for i in range(4)])[:7]
        lp = linprog(np.r_[np.zeros(n),1.], np.vstack(A), np.concatenate(rhs),
                     np.column_stack([eq,np.zeros(len(eq))]), goal, bounds=(None,None), method="highs")
        require(lp.status in (0,2), "Proposal solve failed: "+lp.message)
        if not lp.success:
            return False
        self.spline = BSpline(knots,lp.x[:-1],5)
        pp = PPoly.from_spline(self.spline)
        self.curves = [(left,right,lane.Poly(pp.c[::-1,k])(lane.U*(right-left)))
                       for k,(left,right) in enumerate(zip(pp.x,pp.x[1:])) if right > left]
        self.dest = lane.Poly([self.landing-.01*self.end,.01])
        # Check that lane_change's independent derivative evaluator reproduces
        # the actual LP path and tangent through the stop.
        xy, angle, speed_mps, _ = self.eval(SAMPLE)
        require(np.max(abs(self.spline(xy[:,0])-xy[:,1]))<1.e-8
                and np.max(abs(np.arctan(self.spline(xy[:,0],1))-angle))<1.e-8
                and np.min(speed_mps)>-1.e-8, "Spline evaluation mismatch")
        return True


def steering(path):
    """Bicycle-model front tyre angle at the rear-axle path curvature."""
    time = np.arange(0.,19.801,.001)
    _, _, speed_mps, metrics = path.eval(time)
    delta = np.degrees(np.arctan(WHEELBASE*metrics["curvature_inv_m"]))
    rate = np.gradient(delta, time)
    return dict(peak_deg=F(max(abs(delta))), peak_rate_deg_s=F(max(abs(rate))),
                final_deg=F(delta[-1]), first_stopped_s=F(time[np.flatnonzero(speed_mps > 1.e-5)[-1]+1]),
                integrated_squared_lat_accel=F(np.sum(metrics["accel_lat"]**2)*.001))


def brief(report, path):
    collision = report["collision"]
    actors = collision["actors"]
    cv = collision["constant_velocity_2d_3s"]
    out = dict(yaw_deg=report["motion"]["peak_abs_yaw_edit_deg"], steering=steering(path),
               sat_m=collision["swept_lower_m"], critical=collision["limiting_pair"],
               fore_m=collision["fore"]["m"], aft_m=collision["aft"]["m"],
               outside_m=report["road"]["outer_marking_lower_m"]["35"],
               road_m=report["road"]["road_lower_m"], divider_raw=report["road"]["divider_raw"],
               comfort=report["comfort"]["peak"], passed=report["probe_pass"])
    for k in ("a4","a0","a16","a28"):
        x = actors[k]
        out[k] = dict(swept_lower_m=x["swept_lower_m"],
                      closing_s=(x["min_closing_ttc"] or {}).get("s"),
                      cv_2d_s=cv.get(k,{}).get("s"))
    return out

def compare(a,b):
    """Safety reserve and smoothness relative to the current probe.
    No aggregate utility score trades a new collision against another gain.
    """
    checks = dict(sweep=b["sat_m"]>a["sat_m"],
                  front=b["fore_m"]>=a["fore_m"], rear=b["aft_m"]>=a["aft_m"],
                  outside=b["outside_m"]>=a["outside_m"], road=b["road_m"]>=a["road_m"],
                  yaw=b["yaw_deg"]<a["yaw_deg"],
                  steering=b["steering"]["peak_deg"]<a["steering"]["peak_deg"],
                  steering_rate=b["steering"]["peak_rate_deg_s"]<a["steering"]["peak_rate_deg_s"],
                  lateral_accel=b["comfort"]["accel_lat"]<a["comfort"]["accel_lat"],
                  lateral_jerk=b["comfort"]["jerk_lat"]<a["comfort"]["jerk_lat"],
                  a4_cv=b["a4"]["cv_2d_s"] is None)
    for actor in ("a0","a4","a16","a28"):
        checks[actor+"_clearance"] = b[actor]["swept_lower_m"]>=a[actor]["swept_lower_m"]
        if actor != "a28":
            checks[actor+"_closing"] = b[actor]["closing_s"]>=a[actor]["closing_s"]
        if actor in ("a0","a16"):
            checks[actor+"_cv"] = (b[actor]["cv_2d_s"] or np.inf) >= a[actor]["cv_2d_s"]
    # a28 is travelling ahead after the intervention. Keep its predicted
    # headways explicit even if these are shorter than the original.
    checks["a28_above_two_seconds"] = min(b["a28"]["closing_s"],b["a28"]["cv_2d_s"] or np.inf)>2.
    return [name for name,ok in checks.items() if not ok]


def verify_physical(m, plan):
    """Reconstruct from delivered deltas. Independently test polygon intersections,
    including the interval centres, and preserve the entire camera extrinsic rig.
    """
    import shapely as sh
    rows = plan["rows"]
    target = m.rig.copy()
    target[:, :3, 3] += np.array([r["ego_delta_map_m"] for r in rows])
    theta = np.array([r["ego_delta_yaw_rad"] for r in rows])
    c,s = np.cos(theta), np.sin(theta)
    R = np.stack([c,-s,s,c],-1).reshape(-1,2,2)
    target[:,:2,:3] = R @ m.rig[:,:2,:3]
    delta = target @ np.linalg.inv(m.rig)
    original = m.src["poses"]
    moved = delta[:,None] @ original
    rigerr = float(np.max(abs(np.linalg.inv(target)[:,None] @ moved -
                              np.linalg.inv(m.rig)[:,None] @ original)))
    ego = m.ego.copy()
    ego[:,:2] = (target @ [1.458,0.,.9,1.])[:,:2]
    ego[:,2] = np.arctan2(target[:,1,0],target[:,0,0])
    require(np.max(abs(ego[:,:2]-np.array([r["ego_center_xy_m"] for r in rows])))<1.e-7
            and np.max(abs(ego[:,2]-[r["ego_yaw_rad"] for r in rows]))<1.e-9
            and rigerr<1.e-8 and [r["timestamp_us"] for r in rows]==m.src["stamps"],
            "Incorrect replay")
    a = lane.samples(ego)[0]
    b = lane.samples(m.obs)[0]
    polygons = lane.footprint(a)
    i,j = np.where(np.isfinite(b[...,0]))
    minimum = np.inf
    for start in range(0,len(i),12000):
        x,y = i[start:start+12000], j[start:start+12000]
        minimum = min(minimum,np.min(sh.distance(polygons[x],lane.footprint(b[x,y]))))
    require(minimum>=plan["collision"]["swept_lower_m"]-1.e-6, "Polygon distance check")
    return dict(interval_and_raw_pairs=len(i), min_sampled_euclidean_m=F(minimum),
                raw_cameras=3*len(rows), rig_error=rigerr)


def stations(m, previous, selected):
    """Re-use lane_anchor.station on each real rear axle. The chart shift does
    not change the physical rows or constitute a new 35K appearance result.
    """
    import gzip
    from types import SimpleNamespace
    from lane_anchor import station
    audit = lane.OUT.with_name("tri_lane_anchor.json")
    receipt = json.loads(audit.read_bytes())
    require(receipt["plan_sha256"] == SOURCE and receipt["cpu_replay_verified"]
            and receipt["checkpoint"] == previous["checkpoint"], "Unknown chart reference")
    frames = json.loads(gzip.decompress((lane.g.DATA/"physics/map_tracks.json.gz").read_bytes()))["frames"]
    route = SimpleNamespace(ego=m.rig, offsets=np.array([r["map_offset"] for r in frames]), plan=previous)
    for row in receipt["rows"]:
        idx, shift = station(route,row["raw"],"right_merge")
        require(abs(idx-row["station_raw"])<1.e-6 and np.max(abs(shift-row["shift_m"]))<1.e-7,
                "Failed to replay chart shift")
    route.plan = dict(map=previous["map"],branches={"right_merge_soft":selected})
    rows = []
    for i in range(199):
        location, shift = station(route,i,"right_merge_soft")
        rows.append(dict(raw=i,station_raw=F(location),model_chart_shift_m=shift.round(10).tolist()))
    return dict(source_sha256=sha(audit), old_charts_replayed=len(receipt["rows"]),
                scope="Apply together to cameras and active objects in model space only. No visual probe run.",
                rows=rows)


def build():
    require(sha(lane.OUT)==SOURCE and "wheelbase_m=2.8" in ROLLOUT.read_text(encoding="utf8"),
            "Changed baseline or wheelbase")
    previous = json.loads(lane.OUT.read_bytes())
    m = lane.Map()
    reference = lane.QueueEntry(m)
    old = previous["branches"]["right_merge"]
    require(lane.profile(m,reference)==old, "Lane baseline replay changed")
    baseline = brief(old,reference)
    scores, eligible = [], []
    # Search over timing, final lateral position, and smooth final braking.
    # The clamp on early steering avoids winding up ahead of the pass.
    for landing, amplitude, clear in product((3.48,3.50,3.51,3.52),(.18,.22,.26),(8.05,8.09)):
        path = Candidate(m,landing,amplitude,clear)
        record = dict(control=path.parameters)
        scores.append(record)
        if not path.solve(m):
            record["reject"] = ["linear_proposal_infeasible"]
            continue
        result = lane.profile(m,path)
        metrics = brief(result,path)
        rejected = compare(baseline,metrics)
        if not result["probe_pass"]:
            rejected.append("base_profile_gate")
        record.update(metrics=metrics,reject=rejected)
        if not rejected:
            eligible.append((len(scores)-1,result,path,metrics))
    data = dict(schema="scene065.lane_search.v1", scene=previous["scene"], checkpoint=previous["checkpoint"],
                frames=199,tracks_sha256=previous["tracks_sha256"],catalog_sha256=previous["catalog_sha256"],
                views_sha256=previous["views_sha256"],road_sha256=previous["road_sha256"],
                raw_clock=previous["raw_clock"],removed_actors=[],other_actors_resimulated=False,
                map=previous["map"],source_plan=SOURCE,reference=baseline,limits=lane.LIMITS,
                wheelbase_m=WHEELBASE,geometry_source=sha(ROLLOUT),
                method="Minimum peak slope quintic B-spline LP with C3 compact longitudinal pulse. "
                       "Original exact footprint, collision, dynamics and seam checks applied after optimization.",
                ranking="After relative checks, maximize minimum swept SAT, then minimum longitudinal reserve, "
                        "then minimize heading change. Search over recorded candidates, not a global optimum.",
                caveats="Measured against original log only. Constant-velocity TTC is a diagnostic. "
                        "The 2.8m bicycle model estimates steering. A lower relative risk does not prove safety.",
                gpu_queries=0,recam_queries=0,rendered=False,closed_loop_approved=False,
                trials=scores,eligible=len(eligible),selected=None,branches={})
    if eligible:
        index, chosen, path, metrics = max(eligible,key=lambda p: (
            p[3]["sat_m"], min(p[3]["fore_m"],p[3]["aft_m"]),-p[3]["yaw_deg"]))
        data["selected"] = index
        data["branches"]["right_merge_soft"] = chosen
        data["physical_replay"] = verify_physical(m,chosen)
        data["station_alignment"] = stations(m,previous,chosen)
        data["fit"] = dict(knots=path.spline.t.tolist(),coefficients=path.spline.c.tolist(),
                           degree=5,controls=path.parameters)
        data["tradeoffs"] = dict(a28_cv_2d_s=[baseline["a28"]["cv_2d_s"],metrics["a28"]["cv_2d_s"]],
                                 a28_closing_s=[baseline["a28"]["closing_s"],metrics["a28"]["closing_s"]],
                                 peak_jerk_long=[baseline["comfort"]["jerk_long"],metrics["comfort"]["jerk_long"]])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    opt = parser.parse_args()
    data = build()
    payload = (json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    if not opt.check:
        OUT.write_bytes(payload)
    require(OUT.read_bytes()==payload, "Stale lane search")
    print(len(payload),sha(OUT),"eligible",data["eligible"],"selected",data["selected"])
    if data["eligible"]:
        print(data["trials"][data["selected"]])

