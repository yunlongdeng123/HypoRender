"""Reopen the three offline releases from cold processes and pin their light receipts."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tri_run import HERE,MODEL,immutable,read,require,sha


def verify(case,root):
    deletion=case=="a7_delete"
    version="overlap01" if deletion else "joint01"
    entry=["full_a7_overlap.py","read"] if deletion else ["full_overlap_joint.py",root,"read"]
    folder=HERE/root/"tri"/version
    stamp=sha(folder/"readback.json")
    audit=read(folder/"audit.json")
    proc=subprocess.run([sys.executable,"-Bu",*entry],cwd=HERE,stdout=subprocess.PIPE,check=True)
    cold=json.loads(proc.stdout.splitlines()[-1])
    require(cold==read(folder/"readback.json") and sha(folder/"readback.json")==stamp
            and cold["audit_sha256"]==sha(folder/"audit.json") and cold["frames"]==199
            and cold["images"]==597 and cold["verified"] and cold["offline_only"] and not cold["review_only"]
            and audit["checkpoint"]==MODEL and audit["accepted"] and audit["case"]==case
            and audit["sync_pass"] and audit["cross_view_pass"] and
            not audit["sync_failures"] and not audit["cross_view_failures"],"Cold read failed")
    clips={}
    for k,v in audit["videos"].items():
        f=folder/"media"/v["file"]
        require(f.parent==folder/"media" and f.resolve()==f and sha(f)==v["sha256"] and
                (v["frames"],v["fps"],v["width"],v["height"])==(199,10,832,480),"Video")
        clips[k]=dict(file=str(f.relative_to(HERE)),sha256=v["sha256"],bytes=f.stat().st_size)
    require(sorted(clips)==["front","front_left","front_right"],"Cameras")
    print(case,stamp,flush=True)
    return dict(root=root,reader=entry,reader_sha256=sha(HERE/entry[0]),readback=stamp,
                audit=cold["audit_sha256"],frames_sha256=cold["frames_sha256"],
                images=597,frames=199,cameras=clips,states_sha256=audit["states_sha256"],
                seam=audit["first_of_second"],sync_pass=True,cross_view_pass=True)


if __name__=="__main__":
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    groups={k:verify(k,r) for k,r in (("right10","full_guard01"),("right025","full_guard025_01"),
                                     ("a7_delete","full_a7_01"))}
    out=HERE/"logs/full_series02/selected_releases.json"
    immutable(out,dict(checkpoint=MODEL,groups=groups,images=1791,triples=597,verified=True,
                       code=sha(__file__),training_updates=0,offline_only=True,visual_acceptance=None))
    print(sha(out))
