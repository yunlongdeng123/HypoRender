"""Read-only progress for the local R04 workbench. Do not infer quality from frame counts."""
from pathlib import Path
import json,hashlib,sys,time
BASE=Path(__file__).resolve().parent
CAM=("front_left","front","front_right")
def get(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
def status(path):
    jobs=[]
    for p in sorted(path.glob("*/progress.json"))+sorted(path.glob("*/*/progress.json")):
        if (p.parent/"complete.json").exists():continue
        j=get(p)
        jobs.append(dict(window=p.parent.parent.name,phase=p.parent.name,
                         status=j.get("status"),step=j.get("steps_done"),total=j.get("steps_total")))
    return jobs
def snapshot(queue):
    logs=BASE/"logs"
    top=logs/queue
    snap=get(top/"status.json")
    snap["alive"]=(Path("/proc")/str(snap["controller"])).exists()
    count={}
    for case in snap["cases"]:
        root=BASE/f"full_{case}_01"
        raw=root/"tri"
        cameras={}
        for cam in CAM:
            calls={}
            for stage in ("four","clip","full"):
                for p in (root/"turbo"/stage/cam).glob("batch_*/memory.jsonl"):
                    for line in p.read_bytes().splitlines(keepends=True):
                        if not line.endswith(b"\n"):continue
                        d=json.loads(line)
                        if d["status"]=="prediction_complete" and d["camera"]==cam and d["steps"]==8:
                            calls[d["raw"]]=float(d["seconds"])
            path=raw/cam
            cameras[cam]=dict(predictions=len(calls),seconds=sum(calls.values()),
                source=sha(root/"source"/case/cam/"complete.json"),
                stream=sha(path/"stream.json"),video=sha(path/"video.json"),
                windows=[s for s in (0,78) if (path/str(s)/"formal/complete.json").exists()],
                current=status(path))
        count[case]=dict(prepared=sha(top/(case+"_prepared.json")),cameras=cameras,
                 stages={s:sha(root/"turbo"/(s+".json")) for s in ("four","replay","clip","full")},
                 geometry={k:sha(root/"geometry02"/k/"summary.json") for k in ("clip","full")},
                 zoom={k:sha(root/"geometry02/readback"/(k+".json")) for k in ("clip","full")},
                 native=sha(root/"complete.json"),gate=sha(root/"recam_gate.json"),
                 appearance=sha(root/"display/appearance_release.json"),
                 raw=sha(raw/"audit.json"),aligned=sha(raw/"align04/audit.json"),readback=get(raw/"readback.json"))
    old={}
    for name,folder in (("left05","left05_full01"),("delete_a3","delete_a3_full02")):
        root=BASE/"gpu_runs"/folder/"tri"
        old[name]=dict(aligned=sha(root/"align04/readout.json"),raw=sha(root/"audit.json"),video={})
        for cam in CAM:
            path=root/cam
            old[name]["video"][cam]=sha(path/"video.json")
            if name=="delete_a3" and cam!="front_right" and not old[name]["video"][cam]:
                old[name]["video"][cam]=sha(BASE/"gpu_runs/delete_a3_full01/tri"/cam/"video.json")
            for job in path.glob("boot_*"):
                if status(job):old[name]["current"]=dict(cam=cam,progress=status(job))
    grid=BASE/"full_state02/grid01"
    setup=get(grid/"binding.json")
    coverage={c:sorted(f.stem for f in (grid/c).glob("*.json") if f.stem in setup.get("keys",[])) for c in CAM}
    r16=BASE/"full_a7_windows01"
    a7=get(r16/"status.json")
    if a7:
        a7.update(alive=(Path("/proc")/str(a7["pid"])).exists(),task=status(r16))
    guarded=BASE/"full_guard01"
    arm=get(guarded/"status.json")
    if arm:
        arm.update(alive=(Path("/proc")/str(arm["pid"])).exists(),task=status(guarded/"tri/front_right"))
    return dict(asof=int(time.time()),queue=queue,r16=a7,guard=arm,protocol=get(top/"protocol.json"),early=get(top/"overlap.json"),
              grid=dict(cameras=coverage,expected=len(setup.get("keys",[])),summary=sha(grid/"summary.json")),
              state=snap,groups=count,earlier=old,a3_revision=get(logs/"a3_revision01/status.json").get("stage"))
if __name__=="__main__":
    q=sys.argv[1]
    if not q.isidentifier():raise ValueError("queue")
    print(json.dumps(snapshot(q),allow_nan=False))
