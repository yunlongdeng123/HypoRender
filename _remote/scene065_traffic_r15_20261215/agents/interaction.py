"""Finite-action anticipatory yielding and independent gap acceptance.

Only a3 receives the route request. Ego scores candidate actions using its
delayed observation of the indicator and traffic. Neither policy reads the
other actor's decision, reward, internal mode, or future actions.
"""
from math import hypot


def safe_window(kin, p):
    # Reserve enough swept longitudinal projection even at the largest box support.
    allowance = 0.5 * (hypot(kin["length"], kin["width"]) - kin["length"])
    minimum = p["base_clearance"] + kin["vx"] * p["headway"]
    return minimum + allowance


def gap_test(front, rear, front_v, v, rear_v, limit, horizon):
    f = front + min(front_v - v, 0.0) * horizon
    b = rear + min(v - rear_v, 0.0) * horizon
    return dict(front_lower=f, rear_lower=b, threshold=limit, accept=min(f, b) >= limit)


def merge(cars, t, asked, mode, p):
    if mode in ("并线中", "完成", "放弃"):
        return dict(phase=mode, test=None)
    if not asked:
        return dict(phase="直行", test=None)
    a = cars["a3"]
    front = cars["a9"]
    ego = cars["ego"]
    rear_gap = a["x"] - ego["x"] - (a["length"] + ego["length"]) / 2
    front_gap = front["x"] - a["x"] - (a["length"] + front["length"]) / 2
    test = gap_test(
        front_gap, rear_gap, front["vx"], a["vx"], ego["vx"], safe_window(a, p), p["lateral_duration"]
    )
    if test["accept"]:
        state = "并线中"
    elif t >= p["request_at"] + p["wait"] - 1e-9:
        state = "放弃"
    else:
        state = "等待"
    return dict(phase=state, test=test)


def observe(frame, mask):
    # Construct a local observation; an absent signal leaves all bodies in the world.
    objects = {
        n: {k: b[k] for k in ("x", "y", "vx", "length", "width", "yaw")}
        for n, b in frame["cars"].items()
        if n != "ego"
    }
    return dict(t=frame["t"], objects=objects, signal=frame["signal"] and not mask)


def choose(ego, observation, p, weight, age, preview_left=None):
    v = ego["vx"]
    recovery = min(p["recover"], max(0.0, (p["cruise"] - v) / p["dt"]))
    if observation is None:
        return dict(accel=0.0, mode="保持", options=[], reason="warmup")
    a = observation["objects"]["a3"]
    front = observation["objects"]["a9"]
    # Predict observed vehicles at decision time under constant longitudinal velocity.
    x = a["x"] + a["vx"] * age
    behind = x - ego["x"] - 0.5 * (a["length"] + ego["length"])
    ahead = front["x"] + front["vx"] * age - x - 0.5 * (a["length"] + front["length"])
    lateral = a["y"] > 0.02
    if not observation["signal"] or lateral:
        # Speed recovery never exceeds cruise. Once a3 commits, leave a physical buffer.
        if lateral:
            accel = min(recovery, max(-2.0, 1.2 * (behind - 2.0 - 0.5 * v) + 0.8 * (a["vx"] - v)))
        else:
            accel = recovery
        return dict(
            accel=accel,
            mode="恢复车速" if accel > 1e-6 else ("跟随" if lateral else "保持"),
            options=[],
            reason="lateral" if lateral else "no_signal",
        )
    opts = []
    h = p["preview"] if preview_left is None else max(p["dt"], preview_left)
    for decel in p["decelerations"]:
        # Ego as local leader predicts a3's best feasible reply after each offer.
        # Over the preview, braking stops at v=0 rather than reversing.
        duration = min(h, v / decel) if decel else h
        travel = v * duration - 0.5 * decel * duration ** 2
        loss = v * h - travel
        test = gap_test(
            ahead + (front["vx"] - a["vx"]) * h,
            behind + a["vx"] * h - travel,
            front["vx"],
            a["vx"],
            max(0.0, v - decel * h),
            safe_window(a, p),
            p["lateral_duration"],
        )
        effort = 0.15 * decel ** 2 + 0.05 * (-decel - ego["ax"]) ** 2
        value = weight * float(test["accept"]) - loss - effort
        opts.append(dict(accel=-decel, utility=value, travel_cost=loss, effort=effort, reply=test))
    best = max(opts, key=lambda o: (o["utility"], o["accel"]))
    chosen = best["accel"]
    status = "减速让行" if chosen < 0.0 else ("保留间隙" if v < p["cruise"] - 1e-6 else "保持")
    return dict(accel=chosen, mode=status, reason="predict", preview=h, options=opts)
