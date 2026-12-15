"""Map a surveyed two-lane corridor and measured Waymo vehicle identities to SUMO."""
from pathlib import Path
from math import cos, sin, atan2, dist
import xml.etree.ElementTree as ET
import subprocess
from .road import Road, MAP, MAP_SHA, NAMES, NAMES_SHA, checked, interpolate

IDS = ("a20", "a9", "a3", "ego", "a0")
X0 = -52.0
X1 = 73.0
EDGE = "waymo"


def write_xml(root, path):
    ET.indent(root)
    ET.ElementTree(root).write(str(path), encoding="utf-8", xml_declaration=True)


def measured(road, raw):
    data = checked(MAP, MAP_SHA)["frames"][raw]
    assert data["raw"] == raw
    byid = {b["track_id"]: b for b in data["boxes"]}
    mapping = checked(NAMES, NAMES_SHA)["aliases"]
    angle = road.meta["rotation_rad"]
    origin = road.meta["origin"]
    actors = {}
    for name in IDS:
        if name == "ego":
            T = data["ego"]
            q = [T[i][3] + T[i][0] * 1.458 + T[i][2] * 0.9 for i in (0, 1)]
            length, width, track, yaw = 5.224, 2.05, "ego", atan2(T[1][0], T[0][0])
        else:
            track = mapping[name]
            if track not in byid:
                continue
            b = byid[track]
            assert b["type"] == 1
            q = b["xyz"]
            length, width = b["dimensions"][:2]
            yaw = b["yaw"]
        x, y = [q[i] + data["map_offset"][i] - origin[i] for i in (0, 1)]
        x, y = x * cos(angle) + y * sin(angle), y * cos(angle) - x * sin(angle)
        lane = road.lane(x, y)
        assert lane == (186 if name == "a3" else 182)
        actors[name] = dict(
            track_id=track, x=x, y=y, yaw=yaw - angle, length=length, width=width, lane=lane
        )
    return actors


class Scene:
    def __init__(self):
        self.road = Road()
        self.raw = {raw: measured(self.road, raw) for raw in (5, 175)}
        self.lanes = []
        for pair in [("186", "143"), ("182", "135")]:
            line = self.road.xy[pair[0]] + self.road.xy[pair[1]][1:]
            self.lanes.append(
                [(X0, interpolate(line, X0))]
                + [(x, y) for x, y in line if X0 < x < X1]
                + [(X1, interpolate(line, X1))]
            )

    def network(self, out):
        nodes = ET.Element("nodes")
        for i, x in enumerate((X0, X1)):
            ET.SubElement(nodes, "node", id=str(i), x=str(x), y="1.68", type="priority")
        edges = ET.Element("edges")
        edge = ET.SubElement(
            edges,
            "edge",
            {
                "from": "0",
                "to": "1",
                "id": EDGE,
                "numLanes": "2",
                "speed": "13.89",
                "length": str(X1 - X0),
                "spreadType": "center",
            },
        )
        for i, line in enumerate(self.lanes):
            coords = " ".join("%.9f,%.9f" % p for p in line)
            ET.SubElement(edge, "lane", index=str(i), width="3.18", shape=coords)
        write_xml(nodes, out / "road.nod.xml")
        write_xml(edges, out / "road.edg.xml")
        subprocess.run(
            [
                "netconvert",
                "-n",
                "road.nod.xml",
                "-e",
                "road.edg.xml",
                "--offset.disable-normalization",
                "--precision",
                "9",
                "--output-file",
                "road.net.xml",
            ],
            cwd=out,
            check=True,
        )
        net = ET.parse(out / "road.net.xml")
        for i, line in enumerate(self.lanes):
            lane = net.find(f'.//lane[@id="{EDGE}_{i}"]')
            assert float(lane.get("length")) == X1 - X0
            shape = [tuple(map(float, z.split(","))) for z in lane.get("shape").split()]
            assert len(shape) == len(line)
            diff = [dist(x, y) for x, y in zip(line, shape)]
            assert max(diff) < 0.01 and max(diff[1:-1]) < 1.0e-6
            # Restore original surveyed endpoints after netconvert clips to the junction border.
            lane.set("shape", " ".join("%.9f,%.9f" % p for p in line))
        write_xml(net.getroot(), out / "road.net.xml")

    def layout(self, case):
        obs = self.raw[case["raw"]]
        group = case["layout"]
        ids = case["actors"]
        b = {n: dict(obs[n]) for n in ids}
        if group == "merge":
            b["a3"]["x"] = case["center"]
            for n, ref, sign, gap in [
                ("a9", "a3", 1, case["front"]),
                ("ego", "a3", -1, case["rear"]),
                ("a20", "a9", 1, case["upstream"]),
                ("a0", "ego", -1, case["downstream"]),
            ]:
                if n in b:
                    b[n]["x"] = b[ref]["x"] + sign * (gap + (b[n]["length"] + b[ref]["length"]) / 2)
        elif group != "observed":
            raise ValueError(group)
        for n, z in b.items():
            z["pos"] = z["x"] - X0 + z["length"] / 2
            z["index"] = int(n != "a3")
            z["minimum"] = case["minGap"]
            if case["v"] == 0.0 and n in ("a9", "ego", "a0"):
                front = b[{"a9": "a20", "ego": "a9", "a0": "ego"}[n]]
                z["minimum"] = front["x"] - z["x"] - (front["length"] + z["length"]) / 2 - 1e-6
            assert 0 < z["minimum"] and z["length"] < z["pos"] < X1 - X0
        return b

    def routes(self, case, path):
        root = ET.Element("routes")
        b = self.layout(case)
        for n, z in b.items():
            ET.SubElement(
                root,
                "vType",
                id=n + "Type",
                length=str(z["length"]),
                width=str(z["width"]),
                minGap=str(z["minimum"]),
                speedFactor="1",
                speedDev="0",
                maxSpeed=str(case["maxSpeed"]),
                accel="1.8",
                decel="5.0",
                emergencyDecel="9",
                tau=str(case["tau"]),
                sigma="0",
                carFollowModel="Krauss",
                laneChangeModel="SL2015",
                lcAccelLat="1.1",
                maxSpeedLat="1.25",
                latAlignment="center",
            )
        ET.SubElement(root, "route", id="straight", edges=EDGE)
        for n, z in sorted(b.items(), key=lambda x: -x[1]["pos"]):
            ET.SubElement(
                root,
                "vehicle",
                id=n,
                type=n + "Type",
                route="straight",
                depart="0.0",
                departLane=str(z["index"]),
                departPos=str(z["pos"]),
                departSpeed=str(case["v"]),
            )
        write_xml(root, path)
        return b
