"""Reuse *both* unmodified ReCam windows of a byte-identical native side view.

    python -B tri_reuse.py gpu_runs/creep10_full01 front_left

CPU only. Keep the target's own world, exposure, owner and input receipts.
Reference the original sampler and smoke files directly. No new CUDA work.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import tri_audit as audit
import tri_run as run
from schedule import HERE, require, sha
from tri_observation import COUNT, read


def package(root,cam):
    done,scene=audit.checks(root)
    case=scene.case
    require(root.parent==HERE/"gpu_runs" and root.resolve(strict=True)==root
            and cam in audit.REUSABLE.get(case,()),"Expect an eligible side camera")
    dest=run.folder(root,cam)
    out=root/"outputs"/case/(cam+".json")
    video=dest/"video.json"
    for path in (dest,dest/"stream.json",video,dest/"media",out):
        require(path.resolve()==path, "Unexpected symlink "+str(path))
    require(not any(dest.glob("boot_*")) and not (dest/"state.json").exists(),
            "Cannot replace a sampled stream")
    pin=run.native_check(root,cam)
    require(pin["native_sha256"]==done["receipts"][cam] and pin["method"]=="native",
            "Expected a native target")
    native=read(root/"native"/case/cam/"complete.json",pin["native_sha256"])["rows"]
    donor=audit.donor_camera(root,case,cam)
    require(donor.stream["code"]==run.code(),"Different sampler revision")
    reuse=audit.reuse_record(root,scene,cam,native,donor)
    # The native PNGs and owners were matched byte for byte. Also decode the
    # exact 242 source/condition pairs, outputs and final donor MP4 with PTS.
    for i in range(COUNT):
        donor.frame(i)
    verified=donor.finish()
    if case=="delete_a3":
        require(all(not row["target"][str(scene.owner_ids["a3"])]["n"] for row in native),
                "Deleted actor visible on left")
    path=Path(donor.stream["gate"])
    data=run.combine(pin,[donor.windows[start][1] for start in (0,78)],path)
    require(data==dict(donor.join,case=case),"Donor seam differs")
    summary=dict(**pin,**{k:donor.stream[k] for k in audit.ORIGIN_KEYS},verified=True,
                 joined=str(out),training=0,frames=COUNT,first_of_second=99,reuse=reuse,
                 cut_mae=data["cut_mae"],overlap_mean=float(np.mean(data["overlap_mae"])))
    if (dest/"stream.json").exists():
        require(read(dest/"stream.json").get("reuse")==reuse,"Existing stream has another origin")
    run.immutable(out,data)
    summary["joined_sha256"]=sha(out)
    run.immutable(dest/"stream.json",summary)
    stream_sha=sha(dest/"stream.json")
    if video.exists():
        info=audit.single(root,cam)["report"]
        require(info["reuse"]==reuse and info["input_rgb_sha256"]==verified["input_rgb_sha256"],
                "Existing video mismatch")
        return read(video)
    name=f"{case}_{cam}_recam"
    media=dest/"media"
    media.mkdir(exist_ok=True)
    final=media/(name+".mp4")
    require(final.resolve()==final,"Unexpected media location")
    files=[(Path(r["path"]),r["sha256"]) for r in data["rows"]]
    codec=run.CLIPS["recam"]
    with TemporaryDirectory(dir=media) as tmp:
        v=codec.encode(codec.ffmpeg_path(),Path(tmp),name,[name],{name:files})
        require(v["input_rgb_sha256"]==[verified["input_rgb_sha256"]]
                and sha(dest/"stream.json")==stream_sha and sha(out)==summary["joined_sha256"]
                and sha(donor.root/"tri"/cam/"stream.json")==donor.digest,
                "Output changed during reuse")
        if final.exists():
            require(sha(final)==v["sha256"],"Do not overwrite different video")
        else:
            (Path(tmp)/v["file"]).rename(final)
    v.update(case=case,camera=cam,method="native",source="ReCam",stream_sha256=stream_sha,reuse=reuse)
    run.immutable(video,v)
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("camera",choices=("front_left","front_right"))
    args=p.parse_args()
    v=package(args.root.resolve(strict=True),args.camera)
    print("VERIFIED_REUSE",v["case"],v["camera"],v["frames"],v["stream_sha256"],
          "donor",v["reuse"]["stream_sha256"],"new_formal_steps=0",flush=True)
