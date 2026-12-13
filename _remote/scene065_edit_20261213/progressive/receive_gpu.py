"""Fetch only named review images, video and their small manifests. No raw run downloads."""
import json, os, re, subprocess, sys
from pathlib import Path
from schedule import GROUPS, CHECKS, MODEL, CAM, sha, require

OUT=CHECKS.parent/"gpu"
BASE="/root/autodl-tmp/_wsjob/scene065_edit_20261213/metric/progressive/gpu_runs/"
PY="/root/autodl-tmp/envs/drivingeditor/bin/python"
KEYS={key for cases,_ in GROUPS.values() for key in cases}
SSH=["ssh","-o","ConnectTimeout=12","-o","BatchMode=yes","wm-vgpu-1011"]
def receive(run):
    case,stage=run.rsplit("_",1)
    require(case in KEYS and re.fullmatch("(probe|full)[0-9]+",stage),"Unknown capture")
    dest=OUT/"media"
    require(dest.resolve().drive.upper()=="D:","Use D drive for review media")
    root=BASE+run+"/review/"
    raw=subprocess.check_output(SSH+["cat "+root+"review.json"])
    require(len(raw)<2_000_000,"Large receipt")
    doc=json.loads(raw)
    require(doc["case"]==case and doc["verified"] and doc["checkpoint"]==MODEL
            and doc["probe"]==stage.startswith("probe"),"Review mismatch")
    items={}
    if doc["probe"]:
        require(0<len(doc["rows"])<=18,"Key frame count")
        for row in doc["rows"]:
            require(row["camera"] in CAM and 0<=row["raw"]<199,"raw")
            for prefix,subject in (("",case),("log_","log")):
                f=row[prefix+"file"]
                require(f=="%s_%s_%03d.png"%(subject,row["camera"],row["raw"]),"Image name")
                items[f]=row[prefix+"sha256"]
    else:
        require(3<=len(doc["videos"])<=7,"Clip count")
        for v in doc["videos"]:
            f=v["file"]
            require(v["case"] in (case,"log") and v["camera"] in CAM and v["method"] in ("native","recam")
                    and f=="%s_%s_%s.mp4"%(v["case"],v["camera"],v["method"]),"Clip name")
            items[f]=v["sha256"]
    need=[]
    for f,h in items.items():
        p=dest/f
        if p.exists():
            require(sha(p)==h,"File conflict "+f)
        else:
            need.append(f)
    if need:
        script="""import pathlib,sys,shutil
for name in sys.argv[1:]:
 p=pathlib.Path(name)
 size=p.stat().st_size
 assert not p.is_symlink() and 0<size<(1000000 if p.suffix=='.png' else 36000000)
 print(size,flush=True)
 with p.open('rb') as f: shutil.copyfileobj(f,sys.stdout.buffer)
 sys.stdout.buffer.flush()
"""
        with subprocess.Popen(SSH+["cd "+root+" && "+PY+" -B - "+" ".join(need)],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE) as pr:
            pr.stdin.write(script.encode())
            pr.stdin.close()
            for f in need:
                n=int(pr.stdout.readline(12))
                require(0<n<=36_000_000,"Unexpected size")
                data=pr.stdout.read(n)
                require(len(data)==n,"Incomplete download")
                p=dest/f
                tmp=p.with_suffix(".part")
                tmp.write_bytes(data)
                require(sha(tmp)==items[f],"Wrong digest")
                tmp.replace(p)
            require(pr.wait()==0,"SSH read")
    check=OUT/"checks"/(run+".json")
    if check.exists() and check.read_bytes()!=raw:
        old=json.loads(check.read_bytes())
        require(not doc["probe"] and old["native_sha256"]==doc["native_sha256"]
                and not old["recam"] and doc["recam"],"Different review")
        (dest.resolve().parent/(run+"_prior.json")).write_bytes(check.read_bytes())
    tmp=check.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.replace(check)
    print(run,len(items),"verified",len(need),"downloaded",flush=True)

if __name__=="__main__":
    for which in sys.argv[1:]:
        receive(which)
