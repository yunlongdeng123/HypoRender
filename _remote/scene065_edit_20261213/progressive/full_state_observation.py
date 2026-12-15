"""Synchronous observation adapter for the CPU 35K engine on AutoDL.

Call under a __main__ guard with the same CPU environment as full_state_cpu:

    p = Plans()
    with Observation(p.s) as io:
        batch = io.render(p.commit("a20_start",145))
        rgb = batch["views"]["front"]["rgb"]       # H,W,3 uint8
        K = batch["views"]["front"]["K"]           # zero-based pixel centres

Caller supplies any Scene.compile() transaction from the same environment.
Frame buffers return to the CPU caller only. No files are written by the API.
"""
from concurrent.futures import ProcessPoolExecutor,wait
import multiprocessing
from pathlib import Path
from threading import RLock
import numpy as np
import full_state as f
from full_state import CAM,HERE,require,digest,read,sha
from full_state_cases import Plans,footprints
import full_state_cpu as cpu


class _OutputRig(cpu.Rig):
    def render(self,D,motion,removed):
        result=super().render(D,motion,removed)
        self.pixels={k:result[k] for k in ("rgb","depth","alpha","owner")}
        return result


def _start(k,identity):
    global rig
    cpu.cpu()
    s=f.Scene()
    require(s.identity==identity,"Camera worker is bound to another scene")
    rig=_OutputRig(s,k,HERE)


def _query(commit):
    state=commit.read()
    result=rig.query(state)
    cam=rig.cam
    out=dict(commit_sha256=commit.sha256,raw=state["raw"],camera=cam,**state["views"][cam],
             **rig.pixels,digests=result["layers"],visible_owner_px=result["owners"])
    rig.pixels=None
    return out


def checked(scene,commit):
    require(isinstance(commit,f.Commit),"Expected immutable scene commit")
    w=commit.read()
    req=scene.request(w["raw"])
    for a,r in w["actors"].items():
        if r["source"]=="controlled":req["actors"][a]=f.controlled(r["pose"])
    for a in w["deleted"]:req["actors"][a]=f.removed()
    require(scene.compile(req)==commit,"World, exposure or clock changed after commit")
    return w


class Observation:
    """The API returns only after all three independent cameras have responded."""
    def __init__(self,s):
        self.binding=cpu.binding()
        self.s=s
        self.lock=RLock()
        self.workers=[ProcessPoolExecutor(1,mp_context=multiprocessing.get_context("spawn"),
                                         initializer=_start,initargs=(k,s.identity)) for k in range(3)]

    def render(self,commit):
        with self.lock:
            require(len(self.workers)==3,"Camera pool closed")
            world=checked(self.s,commit)
            tasks=[pool.submit(_query,commit) for pool in self.workers]
            wait(tasks)
            views={}
            for name,job in zip(CAM,tasks):
                view=job.result()
                require(view["camera"]==name and view["commit_sha256"]==commit.sha256
                        and view["raw"]==world["raw"] and
                        all(view[k]==v for k,v in world["views"][name].items()),
                        "Asynchronous view or changed calibration")
                for layer in ("rgb","depth","owner","alpha"):
                    a=view[layer]
                    require(a.shape==((320,480,3) if layer=="rgb" else (320,480))
                            and cpu.signature(a)==view["digests"][layer],"Layer transport error")
                    a.setflags(write=False)
                require(view["rgb"].dtype==np.uint8,"Unexpected RGB")
                views[name]=view
            return dict(commit_sha256=commit.sha256,raw=world["raw"],timestamp_us=world["timestamp_us"],
                        actor_boxes=footprints(world),unknown=world["unknown"],deleted=world["deleted"],
                        views=views)

    def __enter__(self):return self

    def __exit__(self,*exc):
        with self.lock:
            for pool in self.workers:pool.shutdown(wait=True)
            self.workers=[]


def smoke():
    """Receive real arrays in the policy process and compare them against prior hashes."""
    p=Plans()
    s=p.s
    root=HERE/"audit"
    summary=read(root/"summary.json")
    traces={}
    for cam in CAM:
        path=root/(cam+".json")
        require(sha(path)==summary["cameras"][cam]["layer_trace_sha256"],"Baseline trace")
        traces[cam]=read(path)
    results=[]
    with Observation(s) as io:
        require(io.binding==summary["binding"],"CPU backend changed")
        # First trial checks controller-state restoration against a previously recorded run.
        trial=f.Episode.restore(s,(root/"combined.snapshot").read_bytes())
        control,_=trial.step()
        plans=[("mixed",control),("log",p.commit("log",100))]
        plans.extend((key,p.commit(key,i)) for key,i in (
            ("ego_yaw4",70),("steer060",32),("delete_a9",70),("restore_a9",101),
            ("a9_hard_stop",41),("a20_start",145),("a3_joint",70),("three_normal",165),
            ("delete_a7",70),("log",70)))
        for key,commit in plans:
            batch=io.render(commit)
            i=batch["raw"]
            evidence={}
            for cam,z in batch["views"].items():
                if key in ("log","mixed","restore_a9"):
                    ref=traces[cam][i]["mixed" if key=="mixed" else "control"]
                    require(z["digests"]==ref["layers"],"Baseline observation mismatch")
                for target in batch["deleted"]:
                    require(z["visible_owner_px"][target]==0 and target not in batch["actor_boxes"],
                            "Removal did not reach observation")
                # Simulate a consumer modifying its own UI metadata. It must not leak into future states.
                z["K"][0][0]=0.
                require(s.camera[i][cam]["K"][0][0]>0,"Shared mutable calibration")
                evidence[cam]=dict(layers=digest(z["digests"]),rgb=z["digests"]["rgb"],
                                   mean_rgb=float(z["rgb"].mean()))
            results.append(dict(case=key,raw=i,commit=commit.sha256,views=evidence))
        bad=control.read()
        bad["views"]["front"]["timestamp_s"]+=1.
        fake=f.Commit(f.pack(bad),digest(bad))
        try:
            io.render(fake)
            raise AssertionError("Spoofed camera clock accepted")
        except ValueError:pass
        retry=io.render(control)
        require(all(retry["views"][cam]["digests"]==traces[cam][100]["mixed"]["layers"] for cam in CAM),
                "Failed read changed subsequent observation")
    out=HERE/"readout.json"
    doc=dict(schema="scene065.full_state_readout.v1",verified=True,source=s.pin,
        binding=sha(root/"summary.json"),records=results,received_queries=3*(len(results)+1),
        code=sha(Path(__file__)),rejected_clock=True,exact_retry=True,
        layers=["rgb","depth","owner","alpha"],shadow="per-Gaussian factor hash only",
        policy_inference=False,recam=False,visual_acceptance=None,gpu_queries=0)
    cpu.put(out,doc)
    print("Verified readout",doc["received_queries"],sha(out),flush=True)


if __name__=="__main__":smoke()
