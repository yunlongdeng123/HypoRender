"""SUMO is the only vehicle integrator. Current commands affect the next state."""
from pathlib import Path
from copy import deepcopy
from math import sin, cos, radians, isfinite
from dataclasses import asdict
from .bridge import map_state
import hashlib
import json
import libsumo as api
from .scene import Scene
from .contact import sweep
from agents.ego import Controller, observe


def config(path=Path("scenarios/sumo.json")):
    p = json.loads(Path(path).read_text())
    assert (
        p["scene"] == "waymo-val-065"
        and p["dt"] == 0.1
        and len({c["id"] for c in p["cases"]}) == len(p["cases"])
    )
    return p


def expand(p, item):
    c = {**p[item["base"]], **item, "seed": p["seed"], "dt": p["dt"]}
    if "profile" in c:
        c["commands"] = p["profiles"][c["profile"]]
        if c["layout"] == "merge" and not c["commands"]:
            c.pop("profile")
    if c.get("request") is not None:
        if "a3" not in c["actors"] or c["window"] <= 0 or not 0 <= c["request"] < c["duration"]:
            raise ValueError("Request outside simulation")
    if c.get("delay", 0) < 0 or type(c.get("delay", 0)) != int:
        raise ValueError("Invalid observation age")
    for t in [c["duration"], c.get("request") or 0.0, c.get("window", 0.0)] + [
        t for t, a in c.get("commands", [])
    ]:
        if abs(round(t * 10) - t * 10) > 1.0e-8:
            raise ValueError("Times must respect 10 Hz clock")
    assert c["ego"] in ("native", "yield", "hold", "mask") and c["id"].isidentifier()
    assert len(c["actors"]) == len(set(c["actors"])) and "ego" in c["actors"]
    return c


def radius(b):
    return 0.5 * (abs(cos(b["yaw"])) * b["length"] + abs(sin(b["yaw"])) * b["width"])


def gap(back, front):
    return front["x"] - back["x"] - radius(front) - radius(back)


def sim_args(c, out):
    return [
        "sumo",
        "-n",
        str(out / "road.net.xml"),
        "-r",
        str(out / (c["id"] + ".rou.xml")),
        "--step-length",
        str(c["dt"]),
        "--lateral-resolution",
        "0.2",
        "--time-to-teleport",
        "-1",
        "--collision.action",
        "warn",
        "--collision.mingap-factor",
        "0",
        "--seed",
        str(c["seed"]),
        "--no-step-log",
        "true",
        "--precision",
        "9",
        "--fcd-output",
        str(out / (c["id"] + ".fcd.xml")),
        "--fcd-output.acceleration",
        "true",
        "--fcd-output.signals",
        "true",
        "--fcd-output.max-leader-distance",
        "200",
        "--fcd-output.attributes",
        "id,x,y,angle,speed,pos,lane,acceleration,speedLat,posLat,odometer,signals,leaderID,leaderSpeed,leaderGap",
        "--lanechange-output",
        str(out / (c["id"] + ".lc.xml")),
        "--lanechange-output.started",
        "true",
        "--lanechange-output.ended",
        "true",
    ]


def contact_frame(road, previous, endpoint, hit):
    """Resolve the terminal pose using the same piecewise rigid motion as sweep."""
    out = deepcopy(endpoint)
    fraction = (hit["t"] - previous["t"]) / (endpoint["t"] - previous["t"])
    out.update(t=hit["t"], phase="接触终止")
    for n, b in out["cars"].items():
        a = previous["cars"][n]
        for key in ("x", "y", "s", "pos", "v", "vLat", "yaw"):
            b[key] = a[key] + fraction * (b[key] - a[key])
        b["lane"] = road.lane(b["x"], b["y"])
    cars = out["cars"]
    for b in cars.values():
        if b["lead"]:
            front = cars[b["lead"]]
            b["gap"] = front["pos"] - front["length"] - b["pos"]
    if "a3" in cars:
        out.update(front=gap(cars["a3"], cars["a9"]), rear=gap(cars["ego"], cars["a3"]))
    return out


class World:
    def __init__(self, scene, c, out, driver=None, sensor_loop=None):
        if driver is not None and sensor_loop is not None:
            raise ValueError("Select one control source")
        self.sensor_loop = sensor_loop
        self.scene = scene
        self.c = c
        self.out = out
        self.driver = driver or Controller(c)
        self.frames = []
        self.steps = []
        self.contact = None
        self.started = False
        self.indicated = False
        self.external = sensor_loop is not None or driver is not None or c["ego"] != "native"

    def __enter__(self):
        if api.isLoaded():
            raise RuntimeError("libsumo permits one world per process")
        if self.frames:
            raise ValueError("Use a fresh world context")
        c = self.c
        self.b = self.scene.routes(c, self.out / (c["id"] + ".rou.xml"))
        api.start(sim_args(c, self.out))
        try:
            api.simulationStep()
            for n in self.b:
                api.vehicle.setLaneChangeMode(n, 1536 if n == "a3" else 512)
                assert api.vehicle.getSpeedMode(n) == 31
            self.frames.append(self.read(0, "外部巡航" if self.external else "SUMO 跟驰"))
            return self
        except BaseException:
            api.close()
            raise

    def __exit__(self, *args):
        api.close()

    def read(self, k, mode):
        v = api.vehicle
        c = self.c
        t = round(k * c["dt"], 8)
        if set(v.getIDList()) != self.b.keys():
            raise RuntimeError((t, "roster mismatch", v.getIDList()))
        if api.simulation.getStartingTeleportNumber() or api.simulation.getEndingTeleportNumber():
            raise RuntimeError("Teleport")
        if abs(api.simulation.getTime() - t - c["dt"]) > 1e-8:
            raise ValueError("Wrong SUMO clock")
        cars = {}
        for n, z in self.b.items():
            x, y = v.getPosition(n)
            yaw = radians(90.0 - v.getAngle(n))
            length = v.getLength(n)
            x -= 0.5 * length * cos(yaw)
            y -= 0.5 * length * sin(yaw)
            lead = v.getLeader(n, 200)
            has = bool(lead and lead[0])
            source = "SUMO 跟驰"
            if n == "a3":
                source = "SUMO 换道"
            if n == "a20" and "profile" in c and (c["layout"] == "observed" or t > c["commands"][0][0]):
                source = "前车干预"
            if n == "ego" and self.external:
                source = "外部控制"
            cars[n] = dict(
                x=x,
                y=y,
                yaw=yaw,
                length=length,
                width=v.getWidth(n),
                s=v.getDistance(n),
                v=v.getSpeed(n),
                a=v.getAcceleration(n),
                lane=self.scene.road.lane(x, y),
                lead=lead[0] if has else None,
                gap=lead[1] + v.getMinGap(n) if has else None,
                source=source,
                vLat=v.getLateralSpeed(n),
                sumo_lane=v.getLaneID(n),
                pos=v.getLanePosition(n),
                posLat=v.getLateralLanePosition(n),
                signals=v.getSignals(n),
            )
        phase = "车队静止" if max(q["v"] for q in cars.values()) < 0.01 else "纵向跟驰"
        a = cars.get("a3")
        front = rear = None
        if a:
            front = gap(a, cars["a9"])
            rear = gap(cars["ego"], a)
            if abs(a["vLat"]) > 1.0e-6:
                self.started = True
            if a["sumo_lane"] == "waymo_1":
                phase = "已居中" if abs(a["posLat"]) < 0.01 and abs(a["vLat"]) < 0.01 else "驶入目标道"
            elif self.started:
                phase = "正在横移"
            elif not self.indicated:
                phase = "原道直行"
            elif t >= c["request"] + c["window"] - 1.0e-8:
                phase = "请求到期"
            else:
                phase = "等待间隙"
        return dict(
            t=t,
            cars=cars,
            phase=phase,
            ego_mode=mode,
            front=front,
            rear=rear,
            signal=bool(a and a["signals"] & 2),
        )

    def state(self):
        return map_state(self.scene, self.c["raw"], self.frames[-1])

    def snapshot(self):
        # The native lane changer has private intermediate state. Restore by
        # deterministic replay from the same anchor, checking the whole prefix.
        h = hashlib.sha256(
            json.dumps([self.frames, self.steps], sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        return dict(k=len(self.steps), sha256=h, backend=api.getVersion()[1])

    def restore(self, snapshot):
        if (
            self.steps
            or snapshot["backend"] != api.getVersion()[1]
            or not 0 <= snapshot["k"] <= round(self.c["duration"] / self.c["dt"])
        ):
            raise ValueError("Use a fresh matching simulation")
        for _ in range(snapshot["k"]):
            self.step()
        if self.snapshot() != snapshot:
            raise ValueError("Replay prefix mismatch")
        return self

    def step(self):
        if self.contact:
            raise RuntimeError("First physical contact terminates this branch")
        c = self.c
        f = self.frames[-1]
        t = f["t"]
        dt = c["dt"]
        v = api.vehicle
        o = observe(self.frames, c.get("delay", 0), c["ego"] == "mask")
        cmd = self.sensor_loop.control(self.state()) if self.sensor_loop else self.driver.decide(o)
        u = {}
        if cmd.speed is not None:
            if not isfinite(cmd.speed) or cmd.speed < 0:
                raise ValueError("Invalid speed")
            u["ego"] = dict(speed=cmd.speed)
            v.setSpeed("ego", cmd.speed)
        if "profile" in c and (c["layout"] == "observed" or t >= c["commands"][0][0]):
            a = next((a for tau, a in reversed(c["commands"]) if t >= tau), 0.0)
            target = max(0.0, f["cars"]["a20"]["v"] + a * dt)
            v.setSpeed("a20", target)
            u["a20"] = dict(accel=a, speed=target)
        if c.get("request") is not None:
            if t == c["request"]:
                self.indicated = True
                v.changeLane("a3", 1, c["window"])
                u["a3"] = dict(target_lane=1, window=c["window"], signal=2)
            # setSignals only governs this step. The manoeuvre request itself is sent once.
            if (
                self.indicated
                and t < c["request"] + c["window"]
                and f["cars"]["a3"]["sumo_lane"] == "waymo_0"
            ):
                value = f["cars"]["a3"]["signals"] & ~1 | 2
                v.setSignals("a3", value)
                u.setdefault("a3", {})["signal"] = value
        api.simulationStep()
        nxt = self.read(len(self.frames), cmd.mode)
        hit = sweep(f["cars"], nxt["cars"], dt)
        if hit:
            self.contact = dict(hit, t=t + hit["t"])
            self.native_endpoint = nxt
            nxt = contact_frame(self.scene.road, f, nxt, self.contact)
        if not self.scene.road.edges.clear(f["cars"], nxt["cars"]):
            raise RuntimeError("Road boundary")
        native = list(api.simulation.getCollidingVehiclesIDList())
        if native and not hit:
            raise RuntimeError(("SUMO collision discrepancy", t, native))
        self.steps.append(
            dict(
                t=t,
                observation=asdict(o),
                commands=u,
                ego_mode=cmd.mode,
                native_colliding=native,
                change_state=list(v.getLaneChangeState("a3", 1)) if "a3" in self.b else None,
            )
        )
        self.frames.append(nxt)
        return nxt

    def run(self):
        for _ in range(round(self.c["duration"] / self.c["dt"]) - len(self.steps)):
            self.step()
            if self.contact:
                break
        return dict(
            frames=self.frames,
            steps=self.steps,
            contact=self.contact,
            actors=list(self.b),
            initial=self.b,
            config=self.c,
            native_endpoint=getattr(self, "native_endpoint", None),
        )
