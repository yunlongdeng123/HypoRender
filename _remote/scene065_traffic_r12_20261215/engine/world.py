"""Synchronous longitudinal counterfactuals in the scene-065 map frame."""
import copy
import hashlib
import json
import math
import random
from pathlib import Path

from agents.driver import decide, initial

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("a20", "a9", "ego", "a0")


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def configuration(path=None):
    cfg = json.loads(Path(path or ROOT / "scenarios/r12.json").read_text(encoding="utf8"))
    if (cfg["scene"], cfg["raw"], cfg["dt"]) != ("scene065", 175, 0.1):
        raise ValueError("V1 is calibrated only for scene065/raw175 at 10 Hz")
    for profile in cfg["profiles"].values():
        last = -1
        for t, a in profile["commands"]:
            if t < 0 or t <= last or abs(10 * t - round(10 * t)) > 1e-9 or not math.isfinite(a):
                raise ValueError("Commands must use ordered 100 ms boundaries and finite accelerations")
            last = t
    if not all(
        float(x) > 0 and math.isfinite(x) for key, x in cfg["policy"].items() if key != "delay_steps"
    ):
        raise ValueError("Positive, finite driver parameters required")
    delays = cfg["ego_delays"]
    if (
        any(type(d) != int or d < 0 for d in delays)
        or len(set(delays)) != len(delays)
        or cfg["policy"]["delay_steps"] not in delays
        or cfg["duration"] <= 0
    ):
        raise ValueError("Use distinct nonnegative delays including the nominal one")
    return cfg


def _lists_to_tuples(obj):
    return tuple(_lists_to_tuples(x) for x in obj) if isinstance(obj, list) else obj


def integrate(s, v, a, dt):
    active = min(dt, -v / a) if a < 0 else dt
    return s + active * (v + 0.5 * a * active), max(0.0, v + a * dt)


class Simulator:
    @classmethod
    def load(cls, scene="scene065", raw=175, **kwargs):
        if (scene, raw) != ("scene065", 175):
            raise ValueError("Unsupported anchor")
        return cls(**kwargs)

    def __init__(self, *, road=None, cfg=None, rear=False, ego_delay=None):
        if road is None:
            from .geometry import Road

            road = Road()
        self.road = road
        self.cfg = copy.deepcopy(cfg or configuration())
        self.dt = self.cfg["dt"]
        self.actors = NAMES if rear else NAMES[:3]
        self.initial_id = digest([self.cfg, self.road.meta, self.actors])
        self.rng = random.Random(self.cfg["seed"])
        self.contact_handler = self.stop_at_contact
        self.k = 0
        self.t = 0.0
        self.contact = None
        self.controls = {}
        self.selected = "A"
        self.cursor = 0
        self.fixed = {}
        self.values = {n: dict(s=0.0, v=0.0, a=0.0) for n in self.actors}
        self.order = list(self.actors)
        cars = self.frame()["cars"]
        for n in self.actors[1:]:
            d = ego_delay if n == "ego" and ego_delay is not None else self.cfg["policy"]["delay_steps"]
            if not isinstance(d, int) or d < 0:
                raise ValueError("Delay must be a nonnegative integer number of steps")
            self.controls[n] = initial(d, cars[n]["gap"])

    def snapshot(self):
        return copy.deepcopy(
            dict(
                schema=1,
                initial_id=self.initial_id,
                k=self.k,
                t=self.t,
                contact=self.contact,
                controls=self.controls,
                selected=self.selected,
                cursor=self.cursor,
                fixed=self.fixed,
                values=self.values,
                rng=self.rng.getstate(),
            )
        )

    def restore(self, snapshot):
        if snapshot.get("initial_id") != self.initial_id or snapshot.get("schema") != 1:
            raise ValueError("Snapshot belongs to another configuration, map or population")
        d = copy.deepcopy(snapshot)
        self.rng.setstate(_lists_to_tuples(d["rng"]))
        for key in ("k", "t", "contact", "controls", "selected", "cursor", "fixed", "values"):
            setattr(self, key, d[key])
        return self

    def fork(self, snapshot=None):
        obj = Simulator(road=self.road, cfg=self.cfg, rear=len(self.actors) == 4)
        obj.order = list(self.order)
        return obj.restore(snapshot if snapshot is not None else self.snapshot())

    def intervene(self, actor, action):
        """Select a profile on the absolute simulation clock. Followers never see this choice."""
        action = {"hold": "A", "slow_start": "B", "normal_start": "C", "hard_brake": "D"}.get(
            action, action
        )
        if actor != "a20" or action not in self.cfg["profiles"]:
            raise ValueError("Only a20 takes a named external profile")
        self.selected = action
        self.cursor = 0
        return self

    def lock_reference(self, actor, reference):
        """Replay only the chosen actor's own prior control trace for a blocking test."""
        if actor not in ("a0", "a9") or actor not in self.actors or self.k:
            raise ValueError("Invalid reference target or branch time")
        if reference["frames"][0]["cars"][actor]["s"] != 0 or reference["frames"][0]["t"] != 0:
            raise ValueError("Reference must start at this anchor")
        self.fixed[actor] = [row["commands"][actor]["a"] for row in reference["steps"]]
        return self

    def frame(self):
        from .geometry import gap

        cars = {}
        for j, n in enumerate(self.actors):
            data = self.values[n]
            box = self.road.pose(n, data["s"])
            front = self.actors[j - 1] if j else None
            source = "external" if not j else ("reference" if n in self.fixed else "idm")
            cars[n] = dict(
                box,
                **data,
                source=source,
                lead=front,
                gap=gap(box, cars[front]) if j else None,
                on_road=bool(self.road.on_road(n, data["s"]))
            )
        return dict(t=self.t, cars=cars)

    def _choose(self, cars):
        if sorted(self.order) != sorted(self.actors):
            raise ValueError("Each actor must have exactly one action")
        commands = {}
        next_memory = {}
        cursor = self.cursor
        for n in self.order:
            c = cars[n]
            if n == "a20":
                events = self.cfg["profiles"][self.selected]["commands"]
                while cursor < len(events) and round(events[cursor][0] / self.dt) <= self.k:
                    cursor += 1
                a = events[cursor - 1][1] if cursor else 0.0
                commands[n] = dict(a=a if c["v"] > 0 or a > 0 else 0.0, mode="external", obs=None)
            elif n in self.fixed:
                if self.k >= len(self.fixed[n]):
                    raise ValueError("Reference exhausted")
                commands[n] = dict(a=self.fixed[n][self.k], mode="reference", obs=None)
                next_memory[n] = self.controls[n]
            else:
                lead = cars[c["lead"]]
                observation = dict(
                    k=self.k, lead=c["lead"], gap=c["gap"], lead_s=lead["s"], lead_v=lead["v"], v=c["v"]
                )
                a, memory, obs = decide(self.controls[n], observation, self.cfg["policy"])
                commands[n] = dict(a=a, mode=memory["mode"], obs=obs)
                next_memory[n] = memory
        return commands, next_memory, cursor

    @staticmethod
    def stop_at_contact(hit):
        """V1 collision response hook. Stop exactly at first contact."""
        return hit["t"]

    def step(self):
        if self.contact is not None:
            raise RuntimeError("First contact is terminal")
        cars = self.frame()["cars"]
        cmd, controls, cursor = self._choose(cars)
        motion = {n: (q["s"], q["v"], cmd[n]["a"]) for n, q in self.values.items()}
        hit = self.road.contact(motion, self.dt)
        dt = self.dt if hit is None else self.contact_handler(hit)
        row = dict(k=self.k, t=self.t, dt=dt, commands=cmd)
        nxt = {}
        for n, (s, v, a) in motion.items():
            pos, speed = integrate(s, v, a, dt)
            nxt[n] = dict(s=pos, v=speed, a=(speed - v) / dt if dt else 0.0)
        self.values = nxt
        self.k += 1
        self.cursor = cursor
        self.controls = controls
        if hit is not None:
            self.contact = dict(hit, t=self.t + dt)
            self.t = self.contact["t"]
        else:
            self.t = round(self.dt * self.k, 9)
        return row

    def run(self, duration=None):
        if duration is None:
            duration = 0.0 if self.contact is not None else max(0.0, self.cfg["duration"] - self.t)
        count = round(duration / self.dt)
        if count < 0 or abs(count * self.dt - duration) > 1e-9:
            raise ValueError("Duration must be an integral number of time steps")
        trace = dict(actors=list(self.actors), scenario=self.selected, frames=[self.frame()], steps=[])
        for _ in range(count):
            if self.contact is not None:
                break
            trace["steps"].append(self.step())
            trace["frames"].append(self.frame())
        trace["contact"] = self.contact
        return trace


def compare(a, b):
    """Compare matched physical states and controller traces up to the shorter horizon."""
    if a["actors"] != b["actors"]:
        raise ValueError("Pair populations must match")
    out = {}
    for n in a["actors"]:
        pairs = [
            (x["t"], x["cars"][n], y["cars"][n])
            for x, y in zip(a["frames"], b["frames"])
            if x["t"] == y["t"]
        ]
        actions = [
            (x["t"], x["commands"][n], y["commands"][n])
            for x, y in zip(a["steps"], b["steps"])
            if x["t"] == y["t"]
        ]
        if not pairs or pairs[0][0] != a["frames"][0]["t"] or pairs[0][0] != b["frames"][0]["t"]:
            raise ValueError("Unaligned pair")
        out[n] = dict(
            first_obs=next((t for t, c, d in actions if c["obs"] != d["obs"]), None),
            first_action=next((t for t, c, d in actions if abs(c["a"] - d["a"]) > 1e-10), None),
            first_motion=next((t for t, x, y in pairs if abs(x["s"] - y["s"]) > 1e-10), None),
            max_position_delta_m=max(abs(x["s"] - y["s"]) for t, x, y in pairs),
            max_speed_delta_mps=max(abs(x["v"] - y["v"]) for t, x, y in pairs),
            last_paired_t=pairs[-1][0],
        )
    return out
