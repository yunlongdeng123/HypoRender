"""Collect a single validated offline three-camera variant, excluding raw image sequences."""
import argparse

import tri_receive as api
from full_progress import receipt,local,sha,require,MODEL,META,MEDIA,CAM


def receive(run,version="overlap01"):
    case="a7_delete" if run=="a7" else "right025" if run in ("right025","guard025") else "right10"
    root="full_guard01" if run=="guard" else "full_guard025_01" if run=="guard025" else "full_"+case+"_01"
    tag={"overlap01":"overlap","joint01":"joint","join01":"join"}[version]
    stem="tri_full_"+run+"_"+tag
    if run=="a7":root="full_a7_01"
    path=root+"/tri/"+version
    name="tri_full_a7_audit" if run=="a7" else "tri_full_"+run+"_raw"
    raw=local(name)
    bindings=("manifest_sha256","stream_sha256","deleted","first_of_second") if run=="a7" else ("streams",)
    require(raw["verified"] and (run=="a7" or raw["run"]==root) and raw["case"]==case and raw["checkpoint"]==MODEL,
            "Missing original audit")
    record=receipt(path+"/readback.json",stem+"_readback")
    audit=receipt(path+"/audit.json",stem,record["audit_sha256"])
    require(audit["verified"] and record["verified"] and audit["version"]==record["version"]==version
            and audit["images"]==record["images"]==597 and record["frames"]==audit["frames"]==199
            and audit["run"]==record["run"]==root and audit["case"]==record["case"]==case
            and record["sync_pass"]==audit["sync_pass"] and record["cross_view_pass"]==audit["cross_view_pass"]
            and audit["accepted"]==(not record["review_only"]) and record["offline_only"] and not audit["causal"]
            and audit["raw_audit_sha256"]==sha(META/(name+".json"))
            and all(audit[k]==raw[k] for k in bindings+("states_sha256","timestamp_us","limits","checkpoint")),
            "Unverified overlap result")
    for stage in ("four","clip"):
        receipt(path+"/"+stage+".json",stem+"_"+stage,audit["pilots"][stage])
    folder=MEDIA/(tag+"_"+run)
    folder.mkdir(exist_ok=True)
    old=api.MEDIA
    try:
        api.MEDIA=folder
        for cam in CAM:
            video=audit["videos"][cam]
            require(video["file"]==case+"_"+cam+"_"+version+".mp4" and video["camera"]==cam
                    and video["sha256"]==audit["stream_stats"][cam]["video_sha256"]
                    and (video["width"],video["height"],video["frames"],video["fps"])==(832,480,199,10),
                    "Playback mismatch")
            api.fetch_clip(path,video)
    finally:
        api.MEDIA=old
    print(root,record["frames"],len(audit["sync_failures"]),len(audit["cross_view_failures"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",choices=("right10","right025","guard","guard025","a7"))
    p.add_argument("--version",choices=("overlap01","join01","joint01"),default="overlap01")
    receive(**vars(p.parse_args()))
