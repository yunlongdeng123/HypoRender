"""Indicators calculated from the saved physical trajectory, not the command schedule."""
from engine import compare


def require(condition, message):
    if not condition:
        raise ValueError(message)


def measurements(run):
    results = {}
    for name in run["actors"]:
        rows = [(f["t"], f["cars"][name]) for f in run["frames"]]
        start = next((t for t, c in rows if c["s"] > 1e-5 and c["v"] > 0.01), None)
        # Distinguish the first changed command from sustained physical deceleration.
        brake = next(
            (t for i, (t, c) in enumerate(rows[:-1]) if c["a"] < -0.05 and rows[i + 1][1]["a"] < -0.05),
            None,
        )
        stop = None
        if start is not None and rows[-1][1]["v"] < 1e-8:
            last = max(i for i, (_, c) in enumerate(rows) if c["v"] >= 1e-8)
            stop = rows[last + 1][0]
        ttc = []
        jerk = []
        for i, (t, c) in enumerate(rows):
            if c["lead"]:
                u = run["frames"][i]["cars"][c["lead"]]["v"]
                if c["v"] - u > 1e-6 and c["gap"] > 0:
                    ttc.append(c["gap"] / (c["v"] - u))
            if i and t > rows[i - 1][0]:
                jerk.append(abs(c["a"] - rows[i - 1][1]["a"]) / (t - rows[i - 1][0]))
        results[name] = dict(
            start_s=start,
            brake_s=brake,
            stop_s=stop,
            min_gap_m=min((c["gap"] for t, c in rows if c["gap"] is not None), default=None),
            final_gap_m=rows[-1][1]["gap"],
            progress_m=rows[-1][1]["s"],
            final_speed_mps=rows[-1][1]["v"],
            min_ttc_s=min(ttc, default=None),
            max_v_mps=max(c["v"] for t, c in rows),
            max_accel_mps2=max(c["a"] for t, c in rows),
            min_accel_mps2=min(c["a"] for t, c in rows),
            max_abs_jerk_mps3=max(jerk, default=None),
        )
    return results


def events(run, stats, paired, baseline, cfg):
    out = []

    def event(t, actor, kind, detail):
        if t is not None and t <= run["frames"][-1]["t"]:
            out.append(dict(t=t, actor=actor, kind=kind, detail=detail))

    for t, a in cfg["profiles"][run["scenario"]]["commands"]:
        event(t, "a20", "干预", f"目标加速度 {a:+g} m/s²")
    for n, v in stats.items():
        event(v["start_s"], n, "起步", "首次检测到前移与正向速度")
        event(v["brake_s"], n, "制动", "连续两步减速度超过 0.05 m/s² 的首个状态")
        event(v["stop_s"], n, "停车", "停车并保持静止")
        if paired and n != "a20":
            event(paired[n]["first_action"], n, "首次响应", f"相对{baseline}首次改变控制指令")
    if run["contact"]:
        hit = run["contact"]
        event(hit["t"], hit["pair"][0], "接触", " / ".join(hit["pair"]))
    return sorted(out, key=lambda x: x["t"])


def audit_trace(run, cfg):
    """Independent delayed-observation routing and integral checks on all steps."""
    residual = 0.0
    require(len(run["frames"]) == len(run["steps"]) + 1, "State count mismatch")
    for k, row in enumerate(run["steps"]):
        f, g = run["frames"][k : k + 2]
        require(k == row["k"] and f["t"] == row["t"], "Clock drift")
        dt = g["t"] - f["t"]
        require(abs(row["dt"] - dt) < 1e-10, "Integration clock drift")
        for i, n in enumerate(run["actors"]):
            cmd = row["commands"][n]
            c, y = f["cars"][n], g["cars"][n]
            require(
                y["on_road"] and y["v"] >= 0 and y["s"] >= c["s"] - 1e-10,
                "Invalid road or reverse motion",
            )
            a = cmd["a"]
            speed = max(0.0, c["v"] + a * dt)
            ds = (speed ** 2 - c["v"] ** 2) / (2 * a) if abs(a) > 1e-5 else 0.5 * dt * (speed + c["v"])
            residual = max(residual, abs(y["v"] - speed), abs(y["s"] - c["s"] - ds))
            if c["source"] != "idm":
                continue
            require(-cfg["policy"]["max_brake"] <= a <= cfg["policy"]["amax"], "Driver envelope")
            j = k - (run["delay"] if n == "ego" else cfg["policy"]["delay_steps"])
            obs = cmd["obs"]
            if j < 0:
                require(obs is None and a == 0, "Prehistory access")
                continue
            sample = run["frames"][j]["cars"]
            leader = run["actors"][i - 1]
            require(
                obs
                == dict(
                    lead=leader,
                    k=j,
                    gap=sample[n]["gap"],
                    v=sample[n]["v"],
                    lead_v=sample[leader]["v"],
                    lead_s=sample[leader]["s"],
                ),
                "Observation provenance changed",
            )
    require(residual < 1e-8, "Kinematic integration drift")
    return residual


def audit_pair(c, d):
    paired = compare(c, d)
    t = paired["a20"]["first_action"]
    require(t is not None, "Identical profiles")
    require(
        all(x == y for x, y in zip(c["frames"], d["frames"]) if x["t"] <= t),
        "Diverged before intervention",
    )
    require(all(x == y for x, y in zip(c["steps"], d["steps"]) if x["t"] < t), "Commands leaked")
    for n in d["actors"][1:]:
        car = d["frames"][0]["cars"][n]
        out = paired[n]
        parent = paired[car["lead"]]["first_motion"]
        if car["source"] == "reference" or parent is None:
            require(out["first_action"] is None and out["first_motion"] is None, "Blocking failure")
        elif out["first_action"] is not None:
            require(
                parent <= out["first_obs"] <= out["first_action"] < out["first_motion"],
                "Broken causality",
            )
        elif d["contact"] is None:
            raise ValueError("Unexplained missing action from " + n)
    return paired
