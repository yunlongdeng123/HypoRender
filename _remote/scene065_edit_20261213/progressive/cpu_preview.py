"""One CPU-only physical replay worker per camera. Run sequentially in the 2 GiB container."""
import os, sys, time, resource
from schedule import CAM, HERE, CHECKS, MODEL, edit, load, schedule, name, require, sha
import numpy as np
sys.path[:0]=[str(HERE.parent/"ego"),str(HERE.parent)]
import cpu_replay as replay
from scene import NAMES, read, save, CATALOG, SHA

class Select:
    """Use the existing time-varying pose cache, suppress the target before shadow evaluation."""
    def __init__(self, native):
        self.native=native
        self.remove=None
    def render(self,D,motion,removed):
        if self.remove:
            tag=NAMES[self.remove]
            require(tag not in removed and tag in self.native.tags,"target absent")
            motion=dict(motion)
            motion.pop(tag,None)
            removed=set(removed)|{tag}
        view=self.native.render(D,motion,removed)
        self.shadow=self.native.last_shadow.copy()
        return view

def run(k):
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    branches=load()
    require(MODEL==SHA and NAMES==replay.NAMES and CAM==replay.CAMS and
            CATALOG["aliases"]["a3"]=="FDoqPvKui7wiOzIdTqqYiw","registry")
    proof=read(replay.REF/"manifest.json")
    assert proof["sha256"]==MODEL and not proof["engineering"]
    pins={f:sha(CHECKS/(f+".json")) for f in ("longitudinal","lateral")}
    pins.update(cpu=sha(__file__),schedule=sha(HERE/"schedule.py"),renderer=sha(replay.__file__),
                poses=sha(replay.CHECKS/"poses.json"),registry=sha(HERE.parent/"registry.json"))
    start=time.time()
    rt=replay.Timed(k)
    rt.b=Select(rt.b)
    rows=[]
    def render(i,key):
        op=edit(branches,key,i)
        rt.b.remove=op["delete"]
        return rt.render(i,dict(raw=i,ego_delta_map_m=op["ego_delta"],a9_delta_map_m=op["a9_delta"]))
    for i,cases in schedule().items():
        assert proof["frames"][i]["sha256"]==replay.sha(replay.REF/f"raw{i:03d}.png")
        for key in cases:
            rgb,tags=render(i,key)
            shadow=rt.b.shadow
            if key=="log":
                original,owners,sh=rgb,tags,shadow
                cal=replay.delta(original,replay.gold(i,k))
                assert cal["mae"]<.12 and cal["p999"]<=6,(i,cal)
            op=edit(branches,key,i)
            if not any(op["ego_delta"]+op["a9_delta"]) and not op["delete"]:
                assert np.array_equal(rgb,original) and np.array_equal(owners,tags)
            if key=="delete_a3":
                assert not (tags==NAMES["a3"]).any()
            if any(op["ego_delta"]):
                assert np.array_equal(sh,shadow)
            file=name(key,i,k)
            row=dict(raw=i,camera=CAM[k],case=key,file=file,sha256=replay.encode(rgb,HERE/"media"/file),
                     a9_pixels=int((tags==NAMES["a9"]).sum()),a3_pixels=int((tags==NAMES["a3"]).sum()),
                     changed=int((rgb!=original).any(axis=2).sum()),shadow_changes=int((shadow!=sh).sum()),
                     owner_changes=int((owners!=tags).sum()))
            if key=="log": row["calibration"]=cal
            rows.append(row)
        again=render(i,"log")
        assert np.array_equal(original,again[0]) and np.array_equal(owners,again[1]) and np.array_equal(sh,rt.b.shadow)
        print(k,i,len(rows),cal,round(time.time()-start,1),flush=True)
    save(CHECKS/f"cpu_{k}.json",dict(pins=pins,checkpoint=MODEL,rows=rows,restored=len(schedule()),
         peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.time()-start))

def collect():
    parts=[read(CHECKS/f"cpu_{k}.json") for k in range(3)]
    expected=[name(key,i,k) for k in range(3) for i,cases in schedule().items() for key in cases]
    rows=[r for p in parts for r in p["rows"]]
    assert [r["file"] for r in rows]==expected and len(set(expected))==len(expected)
    assert all(p["pins"]==parts[0]["pins"] and p["restored"]==len(schedule()) for p in parts)
    assert all(sha(HERE/"media"/r["file"])==r["sha256"] for r in rows)
    summary=dict(checkpoint=MODEL,pins=parts[0]["pins"],rows=rows,verified=True,
            elapsed_s=sum(p["elapsed_s"] for p in parts),peak_rss_kb=max(p["peak_rss_kb"] for p in parts),
            restores=sum(p["restored"] for p in parts),gpu=False,
            max_mae=max(r["calibration"]["mae"] for r in rows if r["case"]=="log"))
    save(CHECKS/"preview.json",summary)
    print("verified",len(rows),summary["max_mae"])

if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="collect": collect()
    else: run(int(sys.argv[1]))
