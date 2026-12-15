"""Cross-check every WorldSim state against SUMO's native floating car data.

Run from the project root with python -B -m evaluation.check_fcd runs/<name>.
No imports from the trajectory generator, libsumo or the display code are used.
SUMO FCD coordinates refer to the middle of the front bumper. Its leaderGap is
already bumper-to-bumper (unlike TraCI getLeader, which subtracts minGap).
See https://sumo.dlr.de/docs/Simulation/Output/FCDOutput.html .
"""

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

STEP = 0.1
# The run requests 9 decimal places in SUMO's metric FCD output.
ATOL = 1.0e-7
# On this almost-horizontal corridor a subsecond one-lane jump would exceed
# either bound by several multiples. These are audit bounds, not speed limits.
MAX_FRONT_DY = 0.6
MAX_DX_RESIDUAL = 0.15


def require(test, location, what):
    if not test:
        raise ValueError(f"{location}: {what}")


def number(raw, key):
    n = float(raw[key])
    require(math.isfinite(n), key, "non-finite quantity")
    return n


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extent(front, axis, length, width):
    """Project all four rotated box corners onto the local road x-axis."""
    normal = 0.5j * width * axis
    back = front - length * axis
    xs = [(p + side).real for p in (front, back) for side in (-normal, normal)]
    return min(xs), max(xs)


def unpack(native, body):
    nav = math.radians(number(native, "angle"))
    heading = complex(math.sin(nav), math.cos(nav))
    front = complex(number(native, "x"), number(native, "y"))
    length, width = (number(body, key) for key in ("length", "width"))
    require(min(length, width) > 0, native["id"], "vehicle dimensions must be positive")
    return dict(
        front=front,
        center=front - length * 0.5 * heading,
        yaw=math.atan2(heading.imag, heading.real),
        x_interval=extent(front, heading, length, width),
        speed=number(native, "speed"),
        acceleration=number(native, "acceleration"),
        leader=native["leaderID"] or None,
        lane=native["lane"],
        position=number(native, "pos"),
        distance=number(native, "odometer"),
        lateral_speed=number(native, "speedLat"),
        size=(length, width),
    )


def lane_offsets(network):
    """Read lane widths independently so posLat is continuous across a lane change."""
    roads = network.findall("edge")
    require(len(roads) == 1, "network", "this audit expects a single corridor edge")
    offset, result = 0.0, {}
    for i, lane in enumerate(sorted(roads[0].findall("lane"), key=lambda a: int(a.get("index")))):
        width = number(lane.attrib, "width")
        require(width > 0 and i == int(lane.get("index")), "network", "invalid lane geometry")
        result[lane.get("id")] = offset + 0.5 * width
        offset += width
    return result


def verify_frames(trial, xml, offsets):
    """Check the common 10 Hz clock, every actor, and both gap definitions."""
    roster = trial["actors"]
    frames = trial["frames"]
    require(len(set(roster)) == len(roster) and roster, "roster", "invalid participants")
    require(xml.tag == "fcd-export", "XML", "expected SUMO FCD")
    times = xml.findall("timestep")
    require(len(times) == len(frames) >= 2, "clock", "FCD and state counts disagree")
    errors, maxima, minima = {}, {}, {}
    leads, lanes = {n: [] for n in roster}, {n: [] for n in roster}
    counts = dict(vehicles=0, leaders=0, lateral_speeds=0, projections=0, sublane_exceptions=0)
    previous = None
    initial_y = {}
    initial_lateral = {}
    stamp = ""
    ident = ""

    def check(key, difference, tol=ATOL):
        error = abs(difference)
        require(math.isfinite(error) and error <= tol, f"{stamp} {ident}", f"{key} error {error}")
        errors[key] = max(errors.get(key, 0.0), error)

    def peak(key, value):
        maxima[key] = max(maxima.get(key, 0.0), abs(value))

    for k, (frame, time) in enumerate(zip(frames, times)):
        ident = ""
        t = number(frame, "t")
        stamp = f"frame {k}, t={t:.3f}"
        check("time_s", number(time.attrib, "time") - t, 1e-9)
        check("grid_s", k * STEP - t, 1e-9)
        vehicles = time.findall("vehicle")
        native = {v.attrib["id"]: v.attrib for v in vehicles}
        bodies = frame["cars"]
        require(
            len(vehicles) == len(native) and native.keys() == bodies.keys() == set(roster),
            stamp,
            "lost, duplicated or unexpected vehicle",
        )
        states = {n: unpack(native[n], bodies[n]) for n in roster}
        for n, p in states.items():
            p["lateral"] = offsets[p["lane"]] + number(native[n], "posLat")
        if k == 0:
            initial_lateral = {n: s["lateral"] for n, s in states.items()}
            initial_y = {n: s["center"].imag for n, s in states.items()}
        for ident, s in states.items():
            raw, b = native[ident], bodies[ident]
            counts["vehicles"] += 1
            check("center_m", s["center"] - complex(number(b, "x"), number(b, "y")))
            check("yaw_rad", math.remainder(s["yaw"] - number(b, "yaw"), 2 * math.pi))
            check("speed_mps", s["speed"] - number(b, "v"))
            check("acceleration_mps2", s["acceleration"] - number(b, "a"))
            check("lateral_speed_mps", s["lateral_speed"] - number(b, "vLat"))
            counts["lateral_speeds"] += 1
            check("odometer_m", s["distance"] - number(b, "s"))
            check("lane_position_m", s["position"] - number(b, "pos"))
            check("lateral_position_m", number(raw, "posLat") - number(b, "posLat"))
            require(s["lane"] == b["sumo_lane"], stamp, ident + " SUMO lane")
            require(int(raw["signals"]) == b["signals"], stamp, ident + " signal bits")
            leader = s["leader"]
            require(leader == b["lead"] and leader != ident, stamp, ident + " leader")
            # All vehicles use one directed SUMO edge. Also check the order
            # from lane positions so a shared API/serialization error is caught.
            candidates = [
                (q["position"], n)
                for n, q in states.items()
                if q["lane"] == s["lane"] and q["position"] > s["position"]
            ]
            nearest = min(candidates, default=(None, None))[1]
            if nearest != leader:
                # A changing vehicle can already occupy a neighboring sublane.
                # Record these cases without forcing center-based lane order.
                relevant = [n for n in (ident, nearest, leader) if n in states]
                off_center = any(abs(number(native[n], "posLat")) > 0.01 for n in relevant)
                require(off_center, stamp, ident + " native lane order")
                counts["sublane_exceptions"] += 1
            if leader is None:
                require(
                    b["gap"] is None and number(raw, "leaderGap") == -1, stamp, ident + " empty gap"
                )
            else:
                require(leader in states, stamp, ident + " leader not in roster")
                check("leader_gap_m", number(raw, "leaderGap") - number(b, "gap"))
                physical = states[leader]["position"] - states[leader]["size"][0] - s["position"]
                check("leader_from_positions_m", physical - number(b, "gap"))
                if "leaderSpeed" in raw:
                    check("leader_speed_mps", number(raw, "leaderSpeed") - states[leader]["speed"])
                counts["leaders"] += 1
                key = ident + "->" + leader
                minima[key] = min(minima.get(key, math.inf), number(raw, "leaderGap"))
            for trail, value in ((leads[ident], leader), (lanes[ident], s["lane"])):
                if not trail or trail[-1][1] != value:
                    trail.append([t, value])
            if previous is not None:
                old = previous[ident]
                require(s["size"] == old["size"], stamp, ident + " changing body dimensions")
                ds = s["distance"] - old["distance"]
                check("longitudinal_step_m", s["position"] - old["position"] - ds)
                check("euler_step_m", ds - s["speed"] * STEP)
                check("lateral_step_m", s["lateral"] - old["lateral"] - s["lateral_speed"] * STEP)
                displacement = s["front"] - old["front"]
                peak("front_dx_m", displacement.real)
                peak("front_dy_m", displacement.imag)
                body_step = s["center"] - old["center"]
                peak("center_dy_m", body_step.imag)
                peak("yaw_rad", math.remainder(s["yaw"] - old["yaw"], 2 * math.pi))
                require(abs(body_step.imag) <= MAX_FRONT_DY, stamp, ident + " vehicle center jump")
                # SUMO integrates longitudinal motion on the lane. Projection
                # onto x can differ slightly at lane shape/edge transitions.
                bound = max(old["speed"], s["speed"]) * STEP + MAX_DX_RESIDUAL
                require(
                    -MAX_DX_RESIDUAL <= displacement.real <= bound, stamp, ident + " longitudinal jump"
                )
                require(abs(displacement.imag) <= MAX_FRONT_DY, stamp, ident + " lateral jump")
                check("speed_step_mps", s["speed"] - old["speed"] - s["acceleration"] * STEP)
        ident = "a3"
        for field, rear, front in (("front", "a3", "a9"), ("rear", "ego", "a3")):
            if rear in states and front in states:
                gap = states[front]["x_interval"][0] - states[rear]["x_interval"][1]
                check("x_projection_m", gap - number(frame, field))
                counts["projections"] += 1
            else:
                require(frame.get(field) is None, stamp, "spurious " + field)
        previous = states

    return dict(
        frames=len(frames),
        counts=counts,
        max_abs_error=errors,
        max_step=maxima,
        net_lateral_m={n: s["lateral"] - initial_lateral[n] for n, s in previous.items()},
        projected_lateral_displacement_m={
            n: s["center"].imag - initial_y[n] for n, s in previous.items()
        },
        leader_sequence=leads,
        lane_sequence=lanes,
        min_leader_gap_m=minima,
    )


def verify_routes(trial, route):
    """Tie box dimensions and the initial longitudinal setup to SUMO input."""
    roster = trial["frames"][0]["cars"]
    types = {v.get("id"): v.attrib for v in route.findall("vType")}
    vehicles = route.findall("vehicle")
    require(
        len(vehicles) == len(roster) and {v.get("id") for v in vehicles} == roster.keys(),
        "routes",
        "vehicle roster",
    )
    for v in vehicles:
        n = v.get("id")
        b = roster[n]
        kind = types[v.get("type")]
        for field in ("length", "width"):
            require(abs(number(kind, field) - number(b, field)) <= ATOL, n, "route " + field)
        require(abs(number(v.attrib, "departPos") - number(b, "pos")) <= ATOL, n, "spawn location")
        require(abs(number(v.attrib, "departSpeed") - number(b, "v")) <= ATOL, n, "spawn speed")
        require(b["sumo_lane"].rsplit("_", 1)[-1] == v.get("departLane"), n, "spawn lane")


def verify_changes(trial, changes):
    """Compare the separate lane-change log to the checked 10 Hz frames."""
    frames = trial["frames"]
    expected = set()
    for previous, current in zip(frames, frames[1:]):
        for n, b in current["cars"].items():
            if b["sumo_lane"] != previous["cars"][n]["sumo_lane"]:
                expected.add((current["t"], n))
    times = {f["t"]: idx for idx, f in enumerate(frames)}
    require(changes.tag == "lanechanges", "changes", "missing SUMO lane log")
    marks = []
    for event in changes:
        t = number(event.attrib, "time")
        n = event.get("id")
        require(event.tag in ("changeStarted", "change", "changeEnded"), n, "unknown lane event")
        require(t in times and times[t] > 0, n, "lane clock")
        before = frames[times[t] - 1]["cars"][n]
        b = frames[times[t]]["cars"][n]
        for raw, key in (("pos", "pos"), ("speed", "v")):
            require(abs(number(event.attrib, raw) - number(b, key)) <= ATOL, n, "lane event " + raw)
        require(event.get("to") == b["sumo_lane"], n, "lane destination")
        if event.tag == "change":
            require(event.get("from") == before["sumo_lane"] and (t, n) in expected, n, "lane handoff")
            expected.remove((t, n))
        marks.append(dict(actor=n, event=event.tag, t=t))
    require(not expected, "changes", "missing primary lane change")
    return marks


def audit(out):
    summary = (out / "summary.json").read_bytes()
    cases = json.loads(summary)["cases"]
    require(cases, "summary", "no cases")
    network = (out / "road.net.xml").read_bytes()
    offsets = lane_offsets(ET.fromstring(network))
    results = {}
    for ident, entry in cases.items():
        require(Path(ident).name == ident, ident, "not a case name")
        native = (out / (ident + ".fcd.xml")).read_bytes()
        state = (out / (ident + ".json")).read_bytes()
        routes = (out / (ident + ".rou.xml")).read_bytes()
        changes = (out / (ident + ".lc.xml")).read_bytes()
        require(digest(state) == entry["sha256"], ident, "JSON hash mismatch")
        trial = json.loads(state)
        require(trial["id"] == ident, ident, "wrong case ID")
        try:
            if trial.get("contact"):
                # FCD stores the native grid endpoint. The replay stops at the interpolated hit.
                end = trial["native_endpoint"]
                require(
                    trial["frames"][-1]["t"] == trial["contact"]["t"] <= end["t"],
                    ident,
                    "contact clock",
                )
                trial["frames"][-1] = end
            verify_routes(trial, ET.fromstring(routes))
            details = verify_frames(trial, ET.fromstring(native), offsets)
            details["lane_events"] = verify_changes(trial, ET.fromstring(changes))
        except (KeyError, TypeError, ValueError, ET.ParseError) as exc:
            raise ValueError(f"{ident}: {exc}") from exc
        results[ident] = dict(
            fcd_sha256=digest(native),
            state_sha256=digest(state),
            route_sha256=digest(routes),
            changes_sha256=digest(changes),
            **details,
        )
    fields = {key for d in results.values() for key in d["max_abs_error"]}
    maxima = {
        key: max(d["max_abs_error"].get(key, 0.0) for d in results.values()) for key in sorted(fields)
    }
    totals = {
        key: sum(d["counts"][key] for d in results.values())
        for key in next(iter(results.values()))["counts"]
    }
    record = dict(
        passed=True,
        run=out.name,
        summary_sha256=digest(summary),
        network_sha256=digest(network),
        frames=sum(d["frames"] for d in results.values()),
        lane_events=sum(len(d["lane_events"]) for d in results.values()),
        counts=totals,
        max_abs_error=maxima,
        cases=results,
    )
    (out / "fcd_audit.json").write_text(
        json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(f"FCD passed: {len(cases)} cases, {record['frames']} timestamps, {totals}")
    print("Maximum absolute error", maxima)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    audit(parser.parse_args().out)
