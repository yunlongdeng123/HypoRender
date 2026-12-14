"""Pick one shared overlap transition, never shift the timeline."""
import math


def eligible(audit):
    problems=audit.get("sync_failures",[])
    return bool(audit["sync_pass"] is False and problems and all(
        x["issue"]=="motion_matches_shifted_input" and x["camera"] in audit["cameras"]
        and type(x["raw"]) is int and 78<=x["raw"]<=119 and abs(x["lag"]) in (1,2)
        for x in problems))


def allowed(audit):
    bad=[x["raw"] for x in audit["sync_failures"]]
    if all(i>=99 for i in bad):
        return list(range(max(bad)+1,min(120,max(bad)+12)+1))
    if all(i<99 for i in bad):
        return list(range(max(78,min(bad)-11),min(bad)+1))
    return []


def valid(raw,aligned):
    if raw["sync_pass"] is True:
        return aligned.get("first_of_second",99)==99
    if aligned.get("sync_pass") is not True or aligned.get("sync_failures") != []:
        return False
    if aligned.get("registration"):
        from tri_register import profile
        return (aligned["registration"]==profile(raw) and aligned["first_of_second"]==99
                and raw["limits"]==aligned["limits"] and raw["timestamp_us"]==aligned["timestamp_us"]
                and all(aligned["stream_stats"][k]["pts_checked"]==199 and
                        aligned["stream_stats"][k]["timing"]["suspects"]==0 for k in raw["cameras"]))
    if not eligible(raw):
        return False
    note=aligned.get("handover",{})
    costs=note.get("joint_mae",{})
    choices=allowed(raw)
    if not choices or set(costs)!={str(i) for i in choices} or not all(
            math.isfinite(e) and e>=0 for e in costs.values()):
        return False
    return (note.get("raw_alerts")==raw["sync_failures"] and
            aligned["first_of_second"]==min(choices,key=lambda i:costs[str(i)]) and
            raw["limits"]==aligned["limits"] and raw["timestamp_us"]==aligned["timestamp_us"] and
            all(aligned["stream_stats"][k]["pts_checked"]==199 and
                aligned["stream_stats"][k]["timing"]["suspects"]==0 for k in raw["cameras"]))


def choose(root,raw):
    if raw["sync_pass"]:
        return 99,{}
    if not eligible(raw) or not allowed(raw):
        from tri_register import profile
        if profile(raw):
            return 99,{}
        raise ValueError("Cannot change frame identity or timing")
    import tri_audit as a
    import numpy as np
    done,s=a.checks(root)
    cameras=[a.Camera(root,s,k,done) for k in a.CAM]
    def rgb(cam,i,start):
        f=cam.windows[start][1][i-start]
        a.require(f["key"]==f"raw{i:03d}" and f["timestamp_s"]==i/10,"Wrong sample")
        return a.png(f["path"],f["sha256"]).astype("i2")
    costs={str(i):float(np.mean([np.abs(rgb(c,i-1,0)-rgb(c,i,78)).mean() for c in cameras]))
           for i in allowed(raw)}
    return min(allowed(raw),key=lambda i:costs[str(i)]),dict(raw_alerts=raw["sync_failures"],joint_mae=costs)
