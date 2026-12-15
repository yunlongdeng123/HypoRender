"""World-state controller. Delayed observation is separated from actuation."""
from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass(frozen=True)
class Observation:
    t: float
    velocity: float
    lead: Optional[str]
    gap: Optional[float]
    lead_speed: Optional[float]
    observed_t: Optional[float]
    indicator: bool
    lateral_speed: float
    target_lane: bool
    rear: Optional[float]


@dataclass(frozen=True)
class Command:
    speed: Optional[float]
    mode: str


class Driver(Protocol):
    def decide(self, o: Observation) -> Command:
        ...


def observe(frames, delay, mask):
    current = frames[-1]
    ego = current["cars"]["ego"]
    past = frames[-1 - delay] if len(frames) > delay else None
    other = past["cars"].get("a3") if past else None
    return Observation(
        current["t"],
        ego["v"],
        ego["lead"],
        ego["gap"],
        current["cars"][ego["lead"]]["v"] if ego["lead"] else None,
        past["t"] if past else None,
        bool(past and past["signal"] and not mask),
        other["vLat"] if other else 0.0,
        bool(other and other["sumo_lane"] == "waymo_1"),
        past["rear"] if past else None,
    )


class Controller:
    """Longitudinal request only. SUMO retains its safety limits and motion integration."""

    def __init__(self, c):
        self.policy = c["ego"]
        self.dt = c["dt"]
        self.cruise = c["maxSpeed"]
        self.moving = False

    def decide(self, o):
        offer = self.cruise_or_yield(o)
        if offer.speed is None or o.lead_speed is None:
            return offer
        # Current leader from the world-state bus. A comfort-limited request
        # is still subject to SUMO's longitudinal safety checks.
        follow = o.lead_speed + (o.gap - 2.0 - 1.0 * o.velocity) / 1.3
        if follow < min(offer.speed, o.velocity) - 1.0e-6:
            return Command(max(0.0, o.velocity - 3.0 * self.dt, follow), "跟车减速")
        return offer

    def cruise_or_yield(self, o):
        if self.policy == "native":
            return Command(None, "SUMO 跟驰")
        if self.policy == "hold":
            return Command(self.cruise, "保持车速")
        self.moving |= abs(o.lateral_speed) > 0.05 or o.target_lane
        if o.indicator and not self.moving and o.rear is not None and o.rear < 6.5:
            return Command(max(2.4, o.velocity - 1.2 * self.dt), "减速让行")
        if o.velocity < self.cruise - 1.0e-6:
            return Command(min(self.cruise, o.velocity + 0.8 * self.dt), "恢复车速")
        return Command(self.cruise, "巡航")
