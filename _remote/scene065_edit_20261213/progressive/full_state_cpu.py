"""Independent scene-065 CPU evidence. Run under drivingeditor on Linux.

Use a fresh subdirectory of metric/progressive containing full_state*.py.
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 82-84 nice -n 16 python -Bu full_state_cpu.py probe
taskset -c 82-84 nice -n 16 python -Bu full_state_cpu.py audit
Only the final small JSON is published. No device selection or CUDA calls.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

import full_state as f
from full_state import (Scene, Episode, Commit, HERE, CAM, MODEL, NAMES,
                        pack,digest,require,sha,read,transform,na)
import cpu_replay as replay


def cpu():
    require(__debug__ and sys.platform.startswith("linux") and HERE!=f.PROG
            and os.environ.get("CUDA_VISIBLE_DEVICES")==""
            and 0<len(os.sched_getaffinity(0))<=4 and "torch" not in sys.modules,"CPU-only run")


def put(path,obj):
    body=pack(obj)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    with tmp.open("xb") as fh:
        fh.write(body)
    require(not path.exists(),"Retain prior audit data")
    tmp.rename(path)


def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def one(episode,path,reverse=False):
    """Persist both the request result and the controller digest, one record per step."""
    i=episode.next
    commit,actions=episode.step(reverse)
    doc=dict(frame=commit.read(),actions=actions,state_sha=commit.sha256,action_sha=digest(actions),
             snapshot_sha=digest(episode.snapshot()))
    put(path/f"{i:03d}.json",doc)
    return [doc[k] for k in ("state_sha","action_sha","snapshot_sha")]


def prepare(s,root):
    result={}
    for branch in ("combined","log"):
        episode=Episode(s,branch)
        direct=[]
        for i in range(199):
            direct.append(one(episode,root/branch))
            if i==99:
                p=root/(branch+".snapshot")
                with p.open("xb") as fp:fp.write(episode.snapshot())
                require(sha(p)==direct[-1][-1],"Checkpoint write")
        restored=Episode.restore(s,p.read_bytes())
        tail=[one(restored,root/(branch+"_restore")) for _ in range(100,199)]
        require(tail==direct[100:],"History, action or controller changed")
        result[branch]=dict(history=digest(direct),checkpoint_sha256=sha(p),tail=digest(tail),
                            states=digest([r[0] for r in direct]),actions=digest([r[1] for r in direct]),
                            recovered=len(tail),first_difference=None)
        if branch=="combined":
            reverse=Episode(s)
            rejected=0
            for i in range(199):
                if i in (1,58,70,99,100,145,198):
                    snapshot=reverse.snapshot()
                    try:
                        reverse.step(True,lambda r:r["actors"]["a20"].pop("pose"))
                        raise AssertionError("Incomplete pose accepted")
                    except ValueError:
                        require(reverse.snapshot()==snapshot,"Rejected action advanced state")
                        rejected+=1
                require(one(reverse,root/"reverse",True)==direct[i],"Actor order changed frame")
            result[branch].update(reversed=199,rejected=rejected)
    return result


class Rig:
    """Inject absolute-map deltas into the timed bank once, before splatting and shadows."""
    def __init__(self,scene,k,root):
        cpu()
        self.scene,self.k,self.cam=scene,k,CAM[k]
        factory=tempfile.TemporaryFile
        with patch.object(tempfile,"TemporaryFile",lambda *args,**kw:factory(*args,**dict(kw,dir=root))):
            self.rt=replay.Timed(k)
        self.base=self.rt.b
        self.data=self.rt.data
        self.shifted=[]
        for i,view in enumerate(scene.camera):
            T=transform(scene.offsets[70]-scene.offsets[i])@view[self.cam]["T_map_camera"]
            require(np.max(abs(T-self.data["camera"][i]))<1e-8 and
                    np.max(abs(np.asarray(view[self.cam]["K"])-self.base.K))<1e-4,"Camera calibration mismatch")
        self.visual={tag:a for a,tag in NAMES.items()}
        require(set(self.visual)<=set(self.data["tags"]),"Missing owner")

    def render(self,D,motion,removed):
        state=self.state
        edits=state["anchor_edits"]
        delta=np.asarray(edits["ego"])@D if "ego" in edits else D
        move,excluded=dict(motion),set(removed)
        for a,M in edits.items():
            if a=="ego":continue
            tag=NAMES[a]
            require(tag not in excluded,"Asset absent at exposure")
            move[tag]=np.asarray(M)@motion.get(tag,np.eye(4))
        for a in state["deleted"]:
            excluded.add(NAMES[a])
            move.pop(NAMES[a],None)
        i=state["raw"]
        expected=transform(self.scene.offsets[70]-self.scene.offsets[i])@state["views"][self.cam]["T_map_camera"]
        self.err=float(np.max(abs(delta@self.base.T-expected)))
        require(self.err<.001,"CPU camera did not reach the absolute pose")
        view=self.base.render(delta,move,excluded)
        self.view=view
        require(not np.isin(view["owner"],list(excluded)).any(),"Excluded owner visible")
        return view

    def query(self,state,original=False):
        self.state=state
        i=state["raw"]
        require(state["scene_sha256"]==self.scene.identity and
                state["timestamp_us"]==self.scene.stamps[i] and
                state["views"][self.cam]["timestamp_s"]==self.scene.camera[i][self.cam]["timestamp_s"],
                "Wrong transaction or camera")
        self.rt.b=self.base if original else self
        try:
            rgb,owner=self.rt.render(i,dict(raw=i,ego_delta_map_m=[0.]*3,a9_delta_map_m=[0.]*3))
        finally:
            self.rt.b=self.base
        if original:return rgb,owner
        v=self.view
        self.view=None
        require(all(np.isfinite(v[n]).all() for n in ("rgb","depth","alpha")),"Nonfinite layer")
        ids=np.bincount(owner.ravel(),minlength=256)
        layers={key:signature(v[key]) for key in ("rgb","owner","alpha","depth")}
        layers["shadow"]=signature(self.base.last_shadow)
        return dict(layers=layers,owners={a:int(ids[tag]) for tag,a in self.visual.items()},pose_error=self.err)


def binding():
    cpu()
    poses=replay.CHECKS/"poses.json"
    require(sha(poses)=="f51d865b1630b18b513a011b50b2ced097873780783f48bea503eb93d4792ed7" and
            sha(replay.__file__)=="76f5e166b8a8373bf0ee8eb2c62727728783436a4bf6329f9eb388449745a3a8",
            "Timed CPU pipeline changed")
    ref=read(replay.REF/"manifest.json")
    proof=read(poses)
    require(ref["sha256"]==proof["checkpoint"]==MODEL and proof["verified"] and not ref["engineering"]
            and all(sha(replay.cpu_backend.ANCHOR/name)==h for name,h in proof["assets"].items()),
            "CPU 35K binding")
    return dict(poses=sha(poses),reference_sha=sha(replay.REF/"manifest.json"),native=sha(replay.__file__),
                cpu_backend=proof["backend"],rasterizer=proof["rasterizer"],
                code={p.name:sha(p) for p in (Path(__file__),Path(f.__file__))})


def frame(root,plan,i):
    row=read(root/plan/f"{i:03d}.json")
    require(digest(row["frame"])==row["state_sha"] and digest(row["actions"])==row["action_sha"],
            "Changed prepared state")
    return row["frame"]


def worker(k,root,probe):
    cpu()
    s=Scene()
    rig=Rig(s,k,root)
    ref=read(replay.REF/"manifest.json")
    indices=(0,70,100,145,198) if probe else range(199)
    results=[]
    for i in indices:
        log=frame(root,"log",i)
        original,owner=rig.query(log,True)
        control=rig.query(log)
        require(control["layers"]["rgb"]==signature(original) and
                control["layers"]["owner"]==signature(owner),"New API differs from Timed original")
        path=replay.REF/f"raw{i:03d}.png"
        require(sha(path)==ref["frames"][i]["sha256"],"Wrong GPU reference")
        d=replay.delta(original,replay.gold(i,k))
        require(d["mae"]<.12 and d["p999"]<=6,"35K CPU calibration mismatch")
        if k==1:
            record=read(replay.REPLAY/"log_slow4_fast4"/f"raw{i:03d}.json")["outputs"]["log"]
            old=replay.REPLAY/"log"/f"raw{i:03d}.png"
            require(record["source"]=="archived_gpu" and record["sha256"]==sha(old),"Archived provenance")
            with Image.open(old) as saved:
                require(np.array_equal(replay.gold(i,k),np.asarray(saved)),"Archived GPU log mismatch")
        state=frame(root,"combined",i)
        mixed=rig.query(state)
        rev=frame(root,"reverse",i)
        reverse=rig.query(rev)
        require(state==rev and mixed==reverse,"Request order changed rendered layers")
        if i>=100:
            require(rig.query(frame(root,"combined_restore",i))==mixed,"Restored mixed layers changed")
            require(rig.query(frame(root,"log_restore",i))==control,"Restored log layers changed")
        if i in (0,58,70,99,100,145,198):
            require(rig.query(log)==control,"Log recovery after simultaneous intervention")
        deletes={}
        if i in (58,70,80,90,100,145,198):
            for a in ("a9","a7","a3"):
                req=s.request(i)
                req["actors"][a]=f.removed()
                drop=rig.query(s.compile(req).read())
                require(drop["owners"][a]==0 and rig.query(log)==control,"Delete/restore failed")
                deletes[a]=dict(before=control["owners"][a],after=drop["owners"][a],
                                a20=drop["owners"]["a20"],a13=drop["owners"]["a13"],a2=drop["owners"]["a2"],
                                changed=drop["layers"]["rgb"]!=control["layers"]["rgb"])
        results.append(dict(raw=i,state=digest(state),control=control,mixed=mixed,delta=d,deletes=deletes))
        if i%20==0 or i==198:
            print("CPU",CAM[k],i,time.strftime("%T"),flush=True)
    put(root/(CAM[k]+".json"),results)
    if hasattr(rig.rt,"temp"):rig.rt.temp.close()
    return results


def run(mode):
    start=time.monotonic()
    proof=binding()
    root=HERE/mode
    root.mkdir(exist_ok=False)
    probe=mode=="probe"
    if not probe:
        test=read(HERE/"probe/summary.json")
        require(test["binding"]==proof and test["verified"] and test["probe"],"Run this version's CPU probe first")
    s=Scene()
    replay_stats=prepare(s,root)
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context("spawn")) as pool:
        runs=[pool.submit(worker,k,root,probe) for k in range(3)]
        all_rows=[job.result() for job in runs]
    rows=[r for rr in all_rows for r in rr]
    require(all(len({r["state"] for r in t})==1 for t in zip(*all_rows)),"Different world consumed by cameras")
    require(len(rows)==(15 if probe else 597) and proof==binding(),"Changed evidence or coverage")
    cams={}
    for cam,seq in zip(CAM,all_rows):
        cams[cam]=dict(log_rgb_sha256=digest([r["control"]["layers"]["rgb"] for r in seq]),
            mixed_rgb_sha256=digest([r["mixed"]["layers"]["rgb"] for r in seq]),
            layer_trace_sha256=sha(root/(cam+".json")),
            mixed_changed=sum(r["control"]["layers"]["rgb"]!=r["mixed"]["layers"]["rgb"] for r in seq),
            deletes={str(r["raw"]):r["deletes"] for r in seq if r["deletes"]})
    stats=dict(schema="scene065.full_state_cpu.v1",verified=True,probe=probe,binding=proof,source=s.pin,
               cameras=cams,recovery=replay_stats,compared_cpu_frames=len(rows),cpu_pixel_mismatches=0,
               restored_query_pairs=sum(r["raw"]>=100 for r in rows)*2,
               reversed_order_queries=len(rows),first_difference=None,renderer_fields=["rgb","alpha","owner","depth","shadow"],
               same_cpu_baseline="unmodified ego/cpu_replay.Timed on same pinned 35K asset",
               archived_front_gpu_equal_to_gold=len(all_rows[1]),
               cross_backend=dict(max_mae=max(r["delta"]["mae"] for r in rows),
                   max_p999=max(r["delta"]["p999"] for r in rows),maximum=max(r["delta"]["maximum"] for r in rows),
                   different_images=sum(r["delta"]["maximum"]>0 for r in rows)),
               cpu_rig_max_abs=max(r["mixed"]["pose_error"] for r in rows),gpu_queries=0,
               visual_acceptance=None,recam=False,controller="seeded test only, no driving policy",
               elapsed_s=time.monotonic()-start,run_dir=str(root))
    put(root/"summary.json",stats)
    print("Verified",mode,stats["elapsed_s"],sha(root/"summary.json"),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("probe","audit"))
    run(ap.parse_args().mode)
