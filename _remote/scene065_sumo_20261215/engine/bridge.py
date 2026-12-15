"""Optional host hooks. No renderer or neural model is loaded by this module."""
from dataclasses import dataclass
from typing import Tuple
from math import cos, sin
from agents.ego import Command


@dataclass(frozen=True)
class Object:
    name: str
    track_id: str
    x: float
    y: float
    yaw: float
    length: float
    width: float
    speed: float
    lateral_speed: float
    acceleration: float
    lane: int
    signals: int


@dataclass(frozen=True)
class State:
    """Immutable planar world state in Waymo map coordinates."""

    t: float
    raw_anchor: int
    scene: str
    objects: Tuple[Object, ...]


def map_state(scene, raw, frame):
    meta = scene.road.meta
    x0, y0 = meta["origin"]
    a = meta["rotation_rad"]
    objects = []
    for name, b in frame["cars"].items():
        x, y = b["x"], b["y"]
        objects.append(
            Object(
                name,
                scene.raw[raw][name]["track_id"],
                x0 + cos(a) * x - sin(a) * y,
                y0 + sin(a) * x + cos(a) * y,
                a + b["yaw"],
                b["length"],
                b["width"],
                b["v"],
                b["vLat"],
                b["a"],
                b["lane"],
                b["signals"],
            )
        )
    return State(frame["t"], raw, meta["scene"], tuple(objects))


class SensorLoop:
    """A renderer consumes the physical state. Only its output reaches the planner.

    User-supplied adapter owns the calibration, sensor timing and planner history.
    The tracker returns the next target longitudinal speed in metres per second.
    """

    def __init__(self, render, plan, track):
        self.render, self.plan, self.track = render, plan, track

    def control(self, state):
        sensors = self.render(state)
        trajectory = self.plan(sensors)
        ego = next(v for v in state.objects if v.name == "ego")
        return Command(float(self.track(trajectory, ego)), "轨迹跟踪")
