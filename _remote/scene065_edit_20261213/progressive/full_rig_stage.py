"""Replay entry for full_rig and full_rig_fixed. Keep each stage isolated.

    python -Bu full_rig_stage.py right10
    python -Bu full_rig_stage.py fixed10

Timed initialises its per-camera signed basis once per process and mutates
the availability cache. Run each phase in a clean interpreter. The raw070
anchor uses the exact same packed camera transform in both raster passes.
"""
from pathlib import Path
import argparse
import subprocess
import sys
import numpy as np

import full_rig as f
from full_rig import HERE,sha,read,save,require


def archive():
    import full_rig_fixed as fixed
    class Registered(f.Scene):
        def __init__(self,*args):
            super().__init__(*args)
            registry=read(HERE.parent/"registry.json")
            require(registry["catalog_sha"]==self.scene["catalog_sha256"],"Unbound candidate catalog")
            tags={name:r["tag"] for name,r in registry["aliases"].items() if r["tag"] is not None}
            require(all(tags[k]==v for k,v in self.owner_ids.items()),"Changed actor identity")
            for k in range(3):
                src=HERE.parent/"ego/pose_cache"/f"timed_{k}.npz"
                require(sha(src)==read(f.lr.replay.CHECKS/"poses.json")["pose_files"][k]["sha256"],
                        "Unexpected pose archive")
                with np.load(src,allow_pickle=False) as d:
                    require(set(d["tags"])==set(tags.values()),"Time-varying tag table")
            self.owner_ids=tags
            save(fixed.ROOT/"actor_registry.json",dict(tags=tags,code_sha256=sha(__file__),
                 registry_sha256=sha(HERE.parent/"registry.json"),scope="all exposures, not just raw070"))
    fixed.Scene=Registered
    fixed.verify()


def phase(name):
    original=f.render
    def same_camera(worker,tap,scene,step,cam,prior,entry):
        if step["raw"]!=70:
            return original(worker,tap,scene,step,cam,prior,entry)
        backend=worker.backend
        renderer=backend.render
        traces=[]
        def exact(D,motion,removed):
            # raw070 has a direct identity pre-transform inside Timed.render.
            # Even 2e-7 m of roundoff at a volume boundary changes opacity.
            if not motion and set(removed)==backend.tags:
                require(len(traces)==2 and np.array_equal(traces[-1],worker.delta)
                        and np.max(abs(D-worker.delta))<.001,"Unexpected static pass")
                D=traces[-1]
            traces.append(D.copy())
            return renderer(D,motion,removed)
        backend.render=exact
        try:
            item=original(worker,tap,scene,step,cam,prior,entry)
            require(len(traces)==3 and np.array_equal(*traces[1:]),"Independent camera drift")
            return item
        finally:
            backend.render=renderer
    f.render=same_camera
    save(f.ROOT/"stage_driver.json",dict(code_sha256=sha(__file__),parent_sha256=sha(f.__file__),
          phases=list(f.KEYS),raw070="Use exact joint pre-transform for the isolated static pass"))
    f.main(name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=["fixed10","right10",*f.KEYS])
    c=p.parse_args().case
    if c=="fixed10":
        archive()
    elif c=="right10":
        for stage in f.KEYS:
            subprocess.run([sys.executable,"-Bu",__file__,stage],check=True)
    else:
        phase(c)
