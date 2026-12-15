"""Independent adversarial checks for FCD time, coordinate and gap conversion."""
import math
import unittest
import xml.etree.ElementTree as ET

from evaluation.check_fcd import lane_offsets, verify_frames, verify_changes, verify_routes


class FloatingCarDataTests(unittest.TestCase):
    def setUp(self):
        self.xml = ET.Element("fcd-export")
        self.trial = dict(actors=["a9", "a3", "ego"], frames=[])
        road = ET.fromstring(
            '<net><edge id="edge"><lane index="0" id="r" width="3.2"/>'
            '<lane index="1" id="l" width="3.2"/></edge></net>'
        )
        self.offsets = lane_offsets(road)
        # Deliberately distinct values for native bumper gaps and projected
        # corner gaps. a3 crosses the dashed line at 30 degrees.
        for k in range(2):
            time = ET.SubElement(self.xml, "timestep", time=str(k / 10))
            cars = {}
            for n, x, leader, gap in (
                ("ego", 5, "a3" if k else "a9", 3 if k else 11),
                ("a3", 12, "a9" if k else None, 4 if k else None),
                ("a9", 20, None, None),
            ):
                a3 = n == "a3"
                y = 1.55 + k * 0.1 if a3 else 3.2
                lane = "r" if a3 and not k else "l"
                offset = y if lane == "r" else y - 3.2
                step = 0.41 * k
                values = dict(
                    id=n,
                    x=x + step,
                    y=y,
                    angle=60 if a3 else 90,
                    pos=x + step,
                    odometer=step,
                    speed=4 + k * 0.1,
                    acceleration=k,
                    speedLat=int(a3),
                    posLat=offset,
                    signals=2 if a3 else 0,
                    lane=lane,
                    leaderID=leader or "",
                    leaderGap=gap if gap is not None else -1,
                )
                ET.SubElement(time, "vehicle", {key: str(value) for key, value in values.items()})
                cars[n] = dict(
                    x=x + step - (math.sqrt(3) if a3 else 2),
                    y=y - int(a3),
                    length=4,
                    width=2,
                    yaw=math.pi / 6 if a3 else 0,
                    pos=x + step,
                    s=step,
                    v=4 + k * 0.1,
                    a=k,
                    vLat=int(a3),
                    posLat=offset,
                    lead=leader,
                    gap=gap,
                    sumo_lane=lane,
                    signals=2 if a3 else 0,
                )
            self.trial["frames"].append(
                dict(t=k / 10, cars=cars, front=3.5, rear=7 - 2 * math.sqrt(3) - 0.5)
            )

    def check(self):
        return verify_frames(self.trial, self.xml, self.offsets)

    def test_heading_projection_and_leader_handoff(self):
        result = self.check()
        self.assertEqual(result["leader_sequence"]["ego"], [[0, "a9"], [0.1, "a3"]])
        self.assertEqual(result["lane_sequence"]["a3"], [[0, "r"], [0.1, "l"]])
        self.assertAlmostEqual(result["net_lateral_m"]["a3"], 0.1)
        self.assertLess(max(result["max_abs_error"].values()), 1e-10)

    def test_missing_or_duplicated_actor(self):
        self.xml[0].append(self.xml[0][0])
        with self.assertRaises(ValueError):
            self.check()
        self.xml[0].remove(self.xml[0][1])
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_center_angle_clock_and_signal_drift(self):
        a3 = self.trial["frames"][0]["cars"]["a3"]
        for name in ("x", "y", "yaw", "a", "v", "vLat", "signals", "pos", "posLat", "s"):
            with self.subTest(field=name), self.assertRaises(ValueError):
                old = a3[name]
                try:
                    a3[name] += 1
                    self.check()
                finally:
                    a3[name] = old
        self.xml[1].set("time", "0.2")
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_stale_leader_or_wrong_gap(self):
        ego = self.trial["frames"][1]["cars"]["ego"]
        ego.update(lead="a9", gap=11)
        with self.assertRaises(ValueError):
            self.check()
        # A stale same-lane gap is detectable even if both exports agree.
        ego.update(lead="a3", gap=3.1)
        self.xml[1][0].set("leaderGap", "3.1")
        with self.assertRaisesRegex(ValueError, "leader_from_positions_m"):
            self.check()

    def test_teleport_in_both_exports(self):
        ego = self.trial["frames"][1]["cars"]["ego"]
        ego["y"] += 3.2
        self.xml[1][0].set("y", "6.4")
        with self.assertRaisesRegex(ValueError, "jump"):
            self.check()

    def test_primary_lane_switch_without_lateral_motion(self):
        self.trial["frames"][1]["cars"]["a3"]["vLat"] = 0
        self.xml[1][1].set("speedLat", "0")
        with self.assertRaisesRegex(ValueError, "lateral_step_m"):
            self.check()

    def test_native_lane_log_and_spawn(self):
        route = ET.fromstring(
            '<routes><vType id="v" length="4" width="2"/>'
            '<vehicle id="ego" type="v" departLane="l" departPos="5" departSpeed="4"/>'
            '<vehicle id="a3" type="v" departLane="r" departPos="12" departSpeed="4"/>'
            '<vehicle id="a9" type="v" departLane="l" departPos="20" departSpeed="4"/>'
            "</routes>"
        )
        verify_routes(self.trial, route)
        route[0].set("width", "1")
        with self.assertRaisesRegex(ValueError, "route width"):
            verify_routes(self.trial, route)
        lc = ET.fromstring(
            '<lanechanges><change time="0.100" id="a3" from="r" to="l" pos="12.41" speed="4.1"/></lanechanges>'
        )
        self.assertEqual(verify_changes(self.trial, lc)[0]["actor"], "a3")
        lc[0].set("pos", "20")
        with self.assertRaisesRegex(ValueError, "lane event pos"):
            verify_changes(self.trial, lc)
        lc.remove(lc[0])
        with self.assertRaisesRegex(ValueError, "missing primary lane"):
            verify_changes(self.trial, lc)
