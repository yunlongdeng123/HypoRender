"""Independent 17-frame geometry readback before and after the full 1 m ReCam pass."""
from pathlib import Path
import os
import sys
import time

from full_geometry_probe import ROOT, CAM, CASE, RAWS, evaluate
from tri_run import HERE, MODEL, read, require, sha, immutable


def frames_from(rows,stamp,base):
    base.mkdir(exist_ok=True,parents=True)
    for i in RAWS:
        row=rows[i]
        src=Path(row["path"])
        require(row["raw"]==i and sha(src)==row["sha256"], "Wrong frame")
        target=base/("raw%03d.png"%i)
        if not target.exists():
            os.link(src,target)
        require(os.path.samefile(src,target) and sha(target)==row["sha256"], "Wrong link")
    scores=evaluate(base)
    require(scores["verified"] and scores["checkpoint"]==MODEL,"Measurements")
    summary=scores["summary"]["candidate"]
    events=[]
    for phase in ("early","late"):
        r=summary[phase]
        if r["reference_locked"]:events.append("reference_"+phase)
        if len(r["target_unmeasured"])>=4:events.append("unmeasured_"+phase)
        for k in ("wall_y","roof_top_y"):
            v=r["absolute_landmark_error_px"][k]
            if v["n"]>=4 and v["median"]>6:events.append(k+"_"+phase)
    transition=summary["transition"]["excess_step_px"]
    for k in ("wall_y","roof_top_y","pole_x"):
        if transition[k] is not None and abs(transition[k])>6:events.append(k+"_transition")
    return dict(summary=summary,events=events,stamp=stamp)


def verify(stage):
    base=ROOT/"geometry02/readback"
    data=ROOT/"geometry02"/stage/"front_right"/"metrics.json"
    metrics=read(data)
    require(metrics["verified"] and metrics["stage"]==stage and metrics["camera"]==CAM and
            metrics["checkpoint"]==MODEL and metrics["case"]==CASE, "Metrics")
    frames={int(k):dict(row,raw=int(k)) for k,row in metrics["rows"].items()}
    results={stage:frames_from(frames,sha(data),base/stage)}
    if stage=="full":
        path=ROOT/"outputs"/CASE/(CAM+".json")
        require(sha(path)==read(ROOT/"tri"/CAM/"stream.json")["joined_sha256"], "Right window binding")
        results["raw"]=frames_from(read(path)["rows"],sha(path),base/"raw")
        aligned=ROOT/"tri/align04"
        if (aligned/"audit.json").exists():
            path=aligned/CAM/"frames.json"
            require(sha(path)==read(aligned/"audit.json")["aligned"][CAM],"Alignment")
            results["aligned"]=frames_from(read(path)["rows"],sha(path),base/"aligned")
    out=base/(stage+".json")
    data=dict(checkpoint=MODEL,verified=True,case=CASE,camera=CAM,raws=RAWS,visual_acceptance=None,
              results=results,review=sha(__file__),measure=sha(HERE/"full_geometry_probe.py"),
              scope="Predefined inspection flags for 1 m right view. A threshold is not visual acceptance.")
    immutable(out,data)
    print(sha(out),{s:r["events"] for s,r in results.items()},flush=True)


if __name__=="__main__":
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    if sys.argv[1:]==["clip"]:verify("clip")
    elif sys.argv[1:]==["full"]:verify("full")
    elif sys.argv[1:]==["watch"]:
        verify("clip")
        while not (ROOT/"display/appearance_release.json").exists():
            status=read(HERE/"logs/full_series02/status.json")
            require(CASE not in status["errors"] and status["status"] not in ("finished","incomplete","review_only")
                    and (Path("/proc")/str(status["controller"])).exists(),"Prior stage stopped")
            time.sleep(45)
        verify("full")
    else:raise ValueError(sys.argv[1:])
