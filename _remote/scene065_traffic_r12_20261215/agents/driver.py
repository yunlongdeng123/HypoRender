"""Local causal driver. No access to scenario, world clock, other controllers or future rows."""
from math import sqrt


def initial(delay, gap):
    return dict(delay=delay, history=[], mode="hold", growth=0, gap=gap, anchor=0.0)


def decide(memory, observation, p):
    # Local FIFO includes the current sample. Prehistory was stationary.
    delay = memory["delay"]
    queue = (memory["history"] + [observation])[-(delay + 1) :]
    state = dict(memory, history=queue)
    if len(queue) <= delay:
        return 0.0, state, None
    obs = queue[0]
    v, gap, u = obs["v"], obs["gap"], obs["lead_v"]
    state["growth"] = memory["growth"] + 1 if gap > memory["gap"] + 1e-9 else 0
    state["gap"] = gap
    if memory["mode"] == "hold":
        if (
            obs["lead_s"] - memory["anchor"] < p["release_distance"]
            or state["growth"] < p["growth_steps"]
        ):
            return 0.0, state, obs
        state["mode"] = "follow"

    # Low-speed parking with a stopped leader. Stop by braking, never reset the pose.
    if (
        u < 1e-8
        and observation["v"] <= p["park_speed"]
        and gap <= p["standstill"] + p["park_gap_margin"]
    ):
        state.update(mode="hold", anchor=obs["lead_s"], growth=0)
        return -p["comfort"] if observation["v"] > 0 else 0.0, state, obs

    # Same closing-only IDM variant as the v91 physical ego baseline.
    closing = max(v - u, 0.0)
    target = p["standstill"] + p["headway"] * v + v * closing / (2 * sqrt(p["amax"] * p["comfort"]))
    acc = p["amax"] * (1.0 - (v / p["desired"]) ** 4 - (target / max(0.25, gap)) ** 2)
    return max(-p["max_brake"], min(p["amax"], acc)), state, obs
