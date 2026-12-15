"""Counterfactual merge simulator, 10 Hz. Tick k commands affect k+1."""
import json, hashlib, math, copy, random
from pathlib import Path
from agents.interaction import choose, merge, observe
from .road import ROOT, Road
from .contact import sweep


def signature(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def config(path=None):
    cfg = json.loads(Path(path or ROOT / "scenarios/r15.json").read_text())
    if cfg["dt"] != 0.1 or cfg["raw"] != 5 or cfg["scene"] != "waymo-val-065":
        raise ValueError("Unsupported scene, anchor or clock")
    for key in ("duration", "request_at", "wait", "lateral_duration"):
        if cfg[key] <= 0 or abs(10 * cfg[key] - round(10 * cfg[key])) > 1e-9:
            raise ValueError(key)
    if cfg["request_at"] + cfg["wait"] + cfg["lateral_duration"] > cfg["duration"]:
        raise ValueError("Insufficient horizon")
    if cfg["decelerations"][0] != 0 or min(cfg["decelerations"]) < 0 or cfg["cruise"] <= 0:
        raise ValueError("Invalid motion limits")
    if cfg["preview"] <= 0 or min(cfg["headway"], cfg["base_clearance"], cfg["recover"]) < 0:
        raise ValueError("Invalid preview, recovery or margin")
    return cfg


def as_tuple(x):
    return tuple(as_tuple(y) for y in x) if isinstance(x, list) else x


def curve(t, T, width):
    r = min(max(t / T, 0.0), 1.0)
    return (
        r ** 3 * (10 - 15 * r + 6 * r * r),
        width * 30 * r * r * (1 - r) ** 2 / T,
        width * 60 * r * (1 - r) * (1 - 2 * r) / T ** 2,
    )


def radius(c):
    return (abs(math.cos(c["yaw"])) * c["length"] + abs(math.sin(c["yaw"])) * c["width"]) / 2


def longitudinal(a, b):
    return b["x"] - a["x"] - radius(a) - radius(b)


class Simulator:
    actors = ("a9", "a3", "ego")

    @classmethod
    def load(cls, scene="scene065", raw=5, **kwargs):
        if scene != "scene065" or raw != 5:
            raise ValueError("Unsupported R15 anchor")
        return cls(**kwargs)

    def __init__(self, road=None, cfg=None, initial=None):
        self.road = road or Road()
        self.p = copy.deepcopy(cfg or config())
        self.p.pop("cases", None)
        self.dt = self.p["dt"]
        settings = dict(rear_gap=self.p["rear_gap"], front_gap=None)
        if initial:
            settings.update(initial)
        self.start = self.road.setup(settings)
        self.key = signature([self.p, self.road.meta, self.start])
        self.rng = random.Random(self.p["seed"])
        self.order = list(self.actors)
        self.k = 0
        self.ref_signal = None
        self.contact = None
        self.history = []
        self.offer_at = None
        self.plan = dict(
            rolling=False,
            request=True,
            mask=False,
            lock=None,
            cooperation=self.p["cooperation"],
            observation_steps=self.p["observation_steps"],
        )
        self.merge_t = None
        cars = {}
        for n, b in self.start.items():
            cars[n] = dict(
                b,
                s=0.0,
                vx=self.p["cruise"],
                vy=0.0,
                v=self.p["cruise"],
                ax=0.0,
                ay=0.0,
                a=0.0,
                yaw=0.0,
                source={"a3": "gap_acceptance", "a9": "cruise", "ego": "best_response"}[n],
            )
        self.current = self._frame(0.0, cars, "直行", "保持", False, 0.0)
        self.last_controls = None

    def snapshot(self):
        return copy.deepcopy(
            dict(
                schema=1,
                key=self.key,
                k=self.k,
                current=self.current,
                history=self.history,
                plan=self.plan,
                offer_at=self.offer_at,
                merge_t=self.merge_t,
                ref_signal=self.ref_signal,
                contact=self.contact,
                rng=self.rng.getstate(),
                last_controls=self.last_controls,
            )
        )

    def restore(self, snap):
        if snap.get("key") != self.key or snap.get("schema") != 1:
            raise ValueError("Snapshot mismatch")
        saved = copy.deepcopy(snap)
        self.rng.setstate(as_tuple(saved["rng"]))
        for field in (
            "k",
            "current",
            "history",
            "offer_at",
            "merge_t",
            "ref_signal",
            "plan",
            "contact",
            "last_controls",
        ):
            setattr(self, field, saved[field])
        return self

    def fork(self, snap=None):
        result = copy.copy(self)
        result.order = list(self.order)
        result.p = copy.deepcopy(self.p)
        result.start = copy.deepcopy(self.start)
        result.rng = random.Random()
        return result.restore(snap or self.snapshot())

    def intervene(self, **kwargs):
        if self.k:
            raise ValueError("Fork at the common anchor before assigning the case")
        signal = kwargs.pop("ref_signal", None)
        if kwargs.keys() - self.plan.keys():
            raise ValueError("Unknown intervention")
        x = {**self.plan, **kwargs}
        if x["lock"] not in (None, "a3", "ego") or (x["lock"] == "a3") != (signal is not None):
            raise ValueError("Lock must select an actor and a matched signal for lateral replay")
        if type(x["observation_steps"]) != int or x["observation_steps"] < 0 or x["cooperation"] < 0:
            raise ValueError("Invalid policy argument")
        if signal is not None and (
            len(signal) != round(self.p["duration"] / self.dt) + 1
            or not all(type(x) == bool for x in signal)
        ):
            raise ValueError("A complete boolean indicator trace is required")
        self.ref_signal = list(signal) if signal is not None else None
        self.plan = x
        return self

    def _frame(self, t, cars, phase, ego_mode, signal, progress):
        r = self.road
        for n, b in cars.items():
            b["lane"] = r.lane(b["x"], b["y"])
        a = cars["a3"]
        ego = cars["ego"]
        front = cars["a9"]
        forward = longitudinal(a, front)
        rear = longitudinal(ego, a)
        lead = "a3" if a["lane"] in (182, 135) else "a9"
        ego.update(gap=longitudinal(ego, cars[lead]), lead=lead)
        a.update(gap=forward, lead="a9")
        front.update(gap=None, lead=None)
        return dict(
            t=t,
            cars=cars,
            front=forward,
            rear=rear,
            phase=phase,
            ego_mode=ego_mode,
            progress=progress,
            signal=bool(signal),
        )

    def _actions(self):
        if sorted(self.order) != sorted(self.actors):
            raise ValueError("Every participant must decide exactly once")
        p = self.p
        frame = self.current
        car = frame["cars"]
        t = frame["t"]
        plan = self.plan
        d = plan["observation_steps"]
        queue = (self.history + [observe(frame, plan["mask"])])[-d - 1 :]
        observed = queue[0] if len(queue) > d else None
        action = {}
        for n in self.order:
            if n == "a3":
                action[n] = merge(car, t, plan["request"] and t >= p["request_at"], frame["phase"], p)
                if plan["lock"] == "a3":
                    action[n].update(phase="横移锁定" if t >= p["request_at"] else "直行", test=None)
            elif n == "ego":
                remaining = (
                    None
                    if plan["rolling"] or self.offer_at is None
                    else p["preview"] - (t - self.offer_at)
                )
                action[n] = choose(car[n], observed, p, plan["cooperation"], d * self.dt, remaining)
                if plan["lock"] == "ego":
                    action[n].update(proposed=action[n]["accel"], accel=0.0, mode="纵向锁定")
            else:
                action[n] = dict(accel=0.0)
        return action, queue, observed

    def step(self):
        if self.contact:
            raise RuntimeError("First contact is terminal")
        action, queue, obs = self._actions()
        p = self.p
        dt = self.dt
        now = self.current["t"]
        t = round((self.k + 1) * dt, 9)
        phase = action["a3"]["phase"]
        start = self.merge_t
        if phase == "并线中" and start is None:
            start = now
        frac, vy, ay = curve(
            0.0 if start is None else t - start, p["lateral_duration"], self.road.target
        )
        if start is not None and t >= start + p["lateral_duration"] - 1e-9:
            phase = "完成"
            frac = 1.0
            vy = ay = 0.0
        signal = phase in ("等待", "并线中")
        if self.ref_signal is not None:
            signal = self.ref_signal[self.k + 1]
        cars = {}
        for n, b in self.current["cars"].items():
            ax = action[n].get("accel", 0.0)
            vx = max(0.0, b["vx"] + ax * dt)
            t_move = min(dt, -b["vx"] / ax) if ax < 0.0 else dt
            travel = (b["vx"] + vx) * 0.5 * t_move
            lat = vy if n == "a3" else 0.0
            speed = math.hypot(vx, lat)
            c = dict(
                b,
                x=b["x"] + travel,
                y=self.road.target * frac if n == "a3" else b["y"],
                vx=vx,
                vy=lat,
                v=speed,
                a=(speed - b["v"]) / dt,
                ax=(vx - b["vx"]) / dt,
                ay=ay if n == "a3" else 0.0,
                yaw=math.atan2(lat, vx),
                s=b["s"] + travel,
            )
            if n == self.plan["lock"]:
                c["source"] = "diagnostic_lock"
            cars[n] = c
        old = self.current["cars"]
        hit = sweep(old, cars, dt)
        if hit is not None:
            scale = hit["t"] / dt
            for n, b in cars.items():
                for q in ("x", "y", "s", "yaw", "vx", "vy", "v"):
                    b[q] = old[n][q] + scale * (b[q] - old[n][q])
            frac = self.current["progress"] + scale * (frac - self.current["progress"])
            t = now + hit["t"]
            hit = dict(hit, t=t)
            phase = "接触终止"
        if not self.road.edges.clear(old, cars):
            raise ValueError("Road edge contact or unresolved interval")
        nxt = self._frame(t, cars, phase, action["ego"]["mode"], signal, frac)
        row = dict(k=self.k, t=now, dt=t - now, actions=action, observed=obs)
        self.current = nxt
        self.history = queue
        self.k += 1
        self.merge_t = start
        self.contact = hit
        if obs and obs["signal"] and self.offer_at is None:
            self.offer_at = now
        self.last_controls = copy.deepcopy(action)
        return row

    def run(self, duration=None):
        count = (
            round(self.p["duration"] / self.dt) - self.k
            if duration is None
            else round(duration / self.dt)
        )
        if count < 0 or duration is not None and abs(count * self.dt - duration) > 1e-9:
            raise ValueError("Invalid duration")
        frames = [self.current]
        steps = []
        for _ in range(count):
            if self.contact:
                break
            steps.append(self.step())
            frames.append(self.current)
        outcome = self.current["phase"]
        if outcome == "直行":
            outcome = "未请求"
        if outcome == "横移锁定":
            outcome = "保持原道"
        return dict(
            actors=list(self.actors), frames=frames, steps=steps, contact=self.contact, outcome=outcome
        )


def compare(left, right):
    if left["frames"][0]["t"] != right["frames"][0]["t"]:
        raise ValueError("Compare time-aligned histories")
    d = {}
    for name in Simulator.actors:
        pairs = [
            (a["t"], a["cars"][name], b["cars"][name])
            for a, b in zip(left["frames"], right["frames"])
            if a["t"] == b["t"]
        ]
        d[name] = {}
        for key in ("x", "y", "v", "ax", "yaw"):
            diff = [(t, abs(a[key] - b[key])) for t, a, b in pairs]
            d[name][key] = dict(
                first=next((t for t, x in diff if x > 1e-9), None), peak=max(v for _, v in diff)
            )
    return d
