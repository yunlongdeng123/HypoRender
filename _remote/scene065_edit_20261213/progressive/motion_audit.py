"""Cross-case, full-stream checks. Appearance has no effect on occupancy."""
from schedule import CHECKS, CAM, MODEL, GROUPS, sha, load, require
import json
import math
import numpy as np
from replay_check import current

def streams():
    directory=CHECKS.parent/"gpu"/"checks"
    decoder=json.loads((directory/"decoded.json").read_bytes())
    plans=load()
    require(decoder["verified"] and decoder["checkpoint"]==MODEL,"Run check_download first")
    cases={}
    for path in sorted(directory.glob("*_full*.json")):
        run=json.loads(path.read_bytes())
        c=run["case"]
        if c=="delete_a3":
            continue  # Separate same-time, two-camera presence audit in a3_sequence.py.
        if path!=current(directory,c):
            continue  # The new review has identical native frames and adds ReCam.
        require(run["verified"] and not run["probe"] and run["training"]==0
                and c in plans and c!="delete_a3" and c not in cases
                and run["checkpoint"]==MODEL and len(run["rows"])==3*199
                and run["fps"]==10 and decoder["reviews"][path.name]["review_sha256"]==sha(path),
                "Invalid or unverified track")
        group=next(g for g,(names,_) in GROUPS.items() if c in names)
        ticks=GROUPS[group][1]
        require(run["probe_replay_matches"]==len(ticks)*3,"Sparse replay coverage")
        subject="a9" if group=="creep" else "ego"
        rows=plans[c]
        delta=np.array([r[subject+"_delta_map_m"] for r in rows])
        move=np.linalg.norm(delta,axis=1)
        active=np.flatnonzero(move>0)
        expected={"creep":(131,198),"park":(11,198),"side":(21,95)}[group]
        require(active.tolist()==list(range(expected[0],expected[1]+1)),"Wrong active interval")
        anchor=58 if group=="side" else 160
        require(math.isclose(move[anchor],max(move),abs_tol=1e-6),"Missing peak")
        by_camera={}
        for cam in CAM:
            track=[r for r in run["rows"] if r["camera"]==cam]
            require([r["raw"] for r in track]==list(range(199)),"Camera order")
            visible=[r["raw"] for r in track if r["changed"]]
            require(all(move[i]>0 for i in visible),"Unexpected motion outside interval")
            require(all(r["changed"] or (not r["mae_vs_log"]) for r in track),"Change mismatch")
            if group=="creep" and cam!="front":
                require(not visible,"Side view drift")
            else:
                require(visible and anchor in visible,"No edit effect")
            r=track[anchor]
            by_camera[cam]=dict(changed_frames=len(visible),first_rgb=visible[0] if visible else None,
                    last_rgb=visible[-1] if visible else None,changed_at_anchor=r["changed"],
                    log_a9=r["log_a9_pixels"],a9=r["a9_pixels"],log_a7=r["log_a7_pixels"],a7=r["a7_pixels"])
        cases[c]=dict(camera=by_camera,raw=anchor,physical_interval=expected,subject=subject,
                  offset_m=round(move[anchor],6),gap_m=rows[anchor]["gap_m"],recam=run["recam"],
                  receipt=sha(path),native=run["native_sha256"])
    pairs=[]
    for size in ("05","10"):
        a,b="creep"+size,"stop_back"+size
        if not all(k in cases for k in (a,b)):
            continue
        left,right=plans[a],plans[b]
        metrics={}
        for key in ["gap_m","a9_width_px"]:
            err=[abs(left[i][key]-right[i][key]) for i in range(160,199)]
            metrics[key]=dict(at_160=err[0],max_160_198=max(err))
        pairs.append(dict(actors=[a,b],difference=metrics))
    for size in ("05","10"):
        a,b="stop_back"+size,"stop_forward"+size
        if all(c in cases for c in (a,b)):
            x,y=[cases[c]["camera"]["front"] for c in (a,b)]
            require(x["a9"]<x["log_a9"]==y["log_a9"]<y["a9"],"Parking depth ordering")
    require(cases,"No verified full runs")
    return dict(verified=True,checkpoint=MODEL,raw=[0,198],fps=10,views=list(CAM),cases=cases,
                edited_native=597*len(cases),matched=pairs,source=sha(__file__))

if __name__=="__main__":
    data=streams()
    path=CHECKS.parent/"gpu/checks/motion.json"
    path.write_bytes((json.dumps(data,indent=1,allow_nan=False)+"\n").encode())
    print(data["edited_native"],data["matched"])
    for key,report in data["cases"].items():
        print(key,report["gap_m"],report["camera"]["front"]["a9"],
              [c["changed_frames"] for c in report["camera"].values()])
