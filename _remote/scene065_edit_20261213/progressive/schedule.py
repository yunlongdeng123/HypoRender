"""One source of truth for audited physical queries and sparse review frames."""
import hashlib
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
CHECKS = (HERE / "checks" if (HERE.parent / "libsplat_metric.so").is_file()
          else HERE.parents[2] / "deliverables/research/scene065_edit_20261213/progressive/checks")
MODEL = "1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
CAM = ("front_left","front","front_right")
GROUPS = {
    "creep": (("creep05","creep10"), (130,138,145,152,160,198)),
    "park": (("stop_back05","stop_back10","stop_forward05","stop_forward10"), (10,45,80,119,160,198)),
    "side": (("right025","right05","left05"), (20,39,58,77,96)),
    "delete": (("delete_a3",), (60,70,80,90,119,160))
}
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def require(ok,msg):
    if not ok: raise ValueError(msg)

def load(folder=CHECKS):
    branches={}
    time=None
    for axis in ("longitudinal","lateral"):
        plan=json.loads((folder/(axis+".json")).read_bytes())
        require(plan["checkpoint_sha256"]==MODEL and plan["scene"]=="waymo-val-065",axis)
        for key,case in plan["branches"].items():
            rows=case["rows"]
            require(key not in branches and [r["raw"] for r in rows]==list(range(199)), key)
            now=[r["time_s"] for r in rows]
            if time is None: time=now
            require(np.allclose(time,now,rtol=0,atol=1e-8) and abs(time[0])<1e-8 and
                    max(abs(np.diff(now)-.1))<.001,"retimed")
            a=case["summary"]
            require(a["clear"] and a["swept_lower_m"]>0 and not a["contact_frames"]
                    and not a["uncertified_intervals"],"unverified "+key)
            for r in rows:
                e,m=np.asarray([r["ego_delta_map_m"],r["a9_delta_map_m"]],dtype=float)
                require(e.shape==(3,) and np.isfinite([e,m]).all() and e[2]==m[2]==0,"transform")
                require((not m.any() or key.startswith("creep")) and
                        (not e.any() or key.startswith(("stop_","left","right"))),"unexpected edit")
            branches[key]=rows
    require(set(branches)=={k for cases,_ in GROUPS.values() for k in cases},"cases")
    return branches

def schedule(groups=GROUPS):
    jobs={}
    for g in groups:
        names,frames=GROUPS[g]
        for i in frames:
            jobs.setdefault(i,["log"]).extend(names)
    return dict(sorted(jobs.items()))

def edit(branches,key,i):
    if key=="log": return dict(ego_delta=[0.]*3,a9_delta=[0.]*3,delete=None)
    row=branches[key][i]
    return dict(ego_delta=row["ego_delta_map_m"],a9_delta=row["a9_delta_map_m"],
                delete="a3" if key=="delete_a3" else None)

def name(key,i,k):
    return f"{key}_{CAM[k]}_{i:03d}.png"
