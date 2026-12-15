"""Receive only checked 199-frame review clips and lightweight JSON from AutoDL."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from gpu_review import CLIPS
from schedule import CHECKS, CAM, GROUPS, MODEL, require, sha

BASE=CHECKS.parent/"gpu"
META=BASE/"checks"
MEDIA=BASE/"media"
TARGET=META/"tri_delivery.json"
REMOTE="/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive"
HOST="wm-vgpu-1011"
CASES=tuple(k for keys,_ in GROUPS.values() for k in keys)
SSH=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12",HOST]


def get_json(path,limit=1500000):
    raw=subprocess.check_output(SSH+[f"cd {REMOTE} && test -f {path} && test ! -L {path} && test $(stat -c %s {path}) -lt {limit} && sha256sum {path} && cat {path}"],timeout=45)
    first,content=raw.split(b"\n",1)
    digest=hashlib.sha256(content).hexdigest()
    require(len(content)<limit and first.split()[0].decode()==digest,"Invalid metadata")
    return json.loads(content),content,digest


def write(path,data):
    part=path.with_suffix(".part")
    part.write_bytes(data)
    part.replace(path)


def folder(case,cam=None):
    revision=(case=="stop_back10" or (case=="delete_a3" and cam in (None,"front_right")))
    return "gpu_runs/"+case+("_full02" if revision else "_full01")


def fetch_clip(path,video):
    require(MEDIA.resolve().drive.upper()=="D:" and 0<video["bytes"]<=36_000_000,"Media destination or size")
    dest=MEDIA/video["file"]
    if not dest.exists():
        tmp=dest.with_suffix(".part")
        remote=path+"/media/"+video["file"]
        kind="aligned" if video["method"]=="aligned" else "recam"
        origin=MEDIA/("creep05_"+video["camera"]+"_"+kind+".mp4")
        if origin.is_file() and not origin.is_symlink() and sha(origin)==video["sha256"]:
            actual=subprocess.check_output(SSH+[f"cd {REMOTE} && test ! -L {remote} && sha256sum {remote}"],timeout=45)
            require(actual.split()[0].decode()==video["sha256"],"Changed remote video")
            shutil.copyfile(origin,tmp)
        else:
            with tmp.open("wb") as sink:
                subprocess.run(SSH+[f"cd {REMOTE} && test ! -L {remote} && test $(stat -c %s {remote}) -eq {video['bytes']} && cat {remote}"],
                               stdout=sink,check=True,timeout=240)
        require(sha(tmp)==video["sha256"],"Transfer digest")
        tmp.replace(dest)
    require(not dest.is_symlink() and dest.stat().st_size==video["bytes"] and sha(dest)==video["sha256"],"Video mismatch")
    codec=CLIPS["recam"]
    decoded=codec.decode(codec.ffmpeg_path(),dest,832)
    require(all(video[k]==v for k,v in decoded.items()),"Independent decode mismatch")
    return decoded


def receive(case,cameras,audit):
    release=json.loads(TARGET.read_bytes()) if TARGET.exists() else dict(checkpoint=MODEL,cases={})
    require(release["checkpoint"]==MODEL and case in CASES,"Case or model")
    doc=release["cases"].setdefault(case,dict(streams={},audit=None))
    for cam in cameras:
        require(cam in CAM,"Camera")
        root=folder(case,cam)
        source=f"{root}/tri/{cam}"
        stream,content,digest=get_json(source+"/stream.json",60000)
        v,_,_=get_json(source+"/video.json",30000)
        kind="qwen" if case=="delete_a3" and cam!="front_left" else "native"
        require(stream["checkpoint"]==MODEL and stream["verified"] and stream["case"]==v["case"]==case
                and stream["camera"]==v["camera"]==cam and v["file"]==f"{case}_{cam}_recam.mp4"
                and stream["method"]==v["method"]==kind and v["source"]=="ReCam"
                and stream["root"]==REMOTE+"/"+root and stream["joined"]==f"{REMOTE}/{root}/outputs/{case}/{cam}.json"
                and stream["training"]==0 and stream["smoke_seconds"]>=600 and v["stream_sha256"]==digest
                and stream["first_of_second"]==99 and v["frames"]==stream["frames"]==199
                and (v["fps"],v["width"],v["height"])==(10,832,480)
                and [(w["start"],w["mode"],w["steps"]) for w in stream["windows"]]==[(0,"formal",50),(78,"formal",50)],
                "Unverified stream")
        require(cam not in doc["streams"] or doc["streams"][cam]["stream_sha256"]==digest,"Different existing stream")
        decoded=fetch_clip(source,v)
        proof=f"tri_stream_{case}_{cam}.json"
        write(META/proof,content)
        doc["streams"][cam]=dict(v,receipt=proof,local_decoded=decoded)
        print(case,cam,kind,v["frames"],v["file"],digest,flush=True)
    if audit:
        root=folder(case)
        require(set(doc["streams"])==set(CAM),"Need the three locally decoded streams first")
        result,content,digest=get_json(f"{root}/tri/audit.json")
        require(result["case"]==case and result["run"]==Path(root).name and result["checkpoint"]==MODEL and result["verified"] and
                result["frames"]==199 and tuple(result["cameras"])==CAM and
                result["streams"]=={c:doc["streams"][c]["stream_sha256"] for c in CAM} and
                all(type(result[k]) is bool for k in ("sync_pass","cross_view_pass")),"Mismatched cross-view audit")
        name=f"tri_audit_{case}.json"
        write(META/name,content)
        doc["audit"]=dict(file=name,sha256=digest,sync_pass=result["sync_pass"],cross_view_pass=result["cross_view_pass"])
    write(TARGET,(json.dumps(release,ensure_ascii=False,allow_nan=False,indent=1)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=CASES)
    p.add_argument("cameras",nargs="*")
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    require(args.cameras or args.audit,"Name the camera(s) or request the audit")
    receive(args.case,args.cameras,args.audit)
