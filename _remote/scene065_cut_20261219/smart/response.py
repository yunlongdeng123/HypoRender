"""Paired late cut-in diagnostic for SMART. Never feeds future poses to Engine."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

out = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)

import numpy as np
from check import logged
from server import Engine
from continuity import sat

def run(engine, seed, level, accel, scripted, begin):
    seq = logged(engine, begin)
    x0, y0, yaw = seq[-1]["actors"]["ego"]
    v0 = np.linalg.norm(np.array([x0, y0]) - seq[-2]["actors"]["ego"][:2]) * 10
    records = []
    for raw in range(begin,begin+20,5):
        # The only difference at dispatch is the observed history of that arm.
        result = engine.step(dict(seed=seed, level=level, history=seq))
        assert result["ok"] and result["raw"] == raw and not result["cuda_initialized"]
        a3, a17 = result["decisions"]["a3"], result["decisions"].get("a17", {})
        records.append(dict(raw=raw, history_sha=result["history_sha256"],
                            output_sha=result["steps_sha256"], a3_token=a3["token"],
                            a3_logits=a3["logits_sha256"], mode=a17.get("mode"),
                            a17_token=a17.get("token"), offset=a17.get("end_offset_m"),
                            projected_gap=a17.get("projected_gap_m"),
                            unanchored=result["unanchored"]))
        for step in result["steps"]:
            j = step["raw"]
            t = (j - begin)/10
            d = v0*t + .5*accel*t*t
            actors = dict(step["actors"], ego=[x0+d*math.cos(yaw),y0+d*math.sin(yaw),yaw])
            if level == "L2":
                actors["a17"] = scripted[j]
            seq.append(dict(raw=j, actors=actors))
    pairs = ("ego-a3","ego-a17","a3-a17")
    box = np.zeros((21,3,4))
    for r, fr in enumerate(seq[10:]):
        for c, name in enumerate(("ego","a3","a17")):
            x,y,theta = fr["actors"][name]
            box[r,c] = x,y,0.,theta
    dim = np.array([t["dims"] for t in engine.window(dict(history=seq))[1]["tracks"]
                    if engine.names[t["id"]] in ("ego","a3","a17")])
    hits = sat(box,dim)
    return dict(acceleration_mps2=accel, records=records,
                first_contact_raw={pair:next((i+begin for i,z in enumerate(hits[:,p]) if z),None)
                                   for p,pair in enumerate(pairs)}),box

def paired(engine, seed, level, scripted, begin):
    a, pos_a = run(engine,seed,level,0.,scripted,begin)
    b, pos_b = run(engine,seed,level,-3.,scripted,begin)
    assert a["records"][0] == b["records"][0]
    def delta(field):
        return next((r["raw"] for r,s in zip(a["records"],b["records"]) if r[field] != s[field]),None)
    diff = np.linalg.norm((pos_a-pos_b)[:,:,:2],axis=-1)
    if level == "L2":
        assert not diff[:,2].any()
    return dict(seed=seed, level=level, begin=begin, end=begin+20, arms=[a,b],
                first_diff={k:delta(k) for k in ("history_sha","a3_logits","a3_token","a17_token","mode")},
                positions={name:dict(first_delta_raw=next((i+begin for i,d in enumerate(diff[:,j])
                                 if d > 1e-5),None), max_delta_m=float(diff[:,j].max()))
                           for j,name in enumerate(("ego","a3","a17"))})

if __name__ == "__main__":
    e = Engine()
    scripted = {}
    track = {fr["raw"]:fr["actors"]["a17"] for end in (45,55) for fr in logged(e,end)}
    for j in range(36,56):
        q = (j-35)/35
        x,y,yaw = track[j]
        dx = max(.1,10*(x-track[j-1][0]))
        scripted[j] = [x,y+3.25*q**3*(10-15*q+6*q*q),
                       yaw+math.atan2(3.25*30*q*q*(1-q)**2/3.5,dx)]
    data = [paired(e,seed,level,scripted,begin) for seed in (17,118)
            for level,begin in (("L2",35),("L3",35),("L3",30))]
    files = ("server.py","response.py","check.py","launch.sh")
    receipt = dict(kind="SMART on paired synthetic ego histories, diagnostic only; no UniAD",
                   model=e.model.sha256, script_sha256={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                                        for f in files},
                   history_frames=11, steps=20, pre_intervention_equal=True, paired=data)
    print(json.dumps(receipt, allow_nan=False),file=out)
