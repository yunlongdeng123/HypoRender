"""Receive only the verified, small left-camera 4/17-frame previews to D:."""
import argparse
from pathlib import Path
import hashlib
import json
import subprocess
import re
from PIL import Image
import numpy as np

from quick_page import GPU,ROLES,FRAMES,check_sampling
from tri_receive import SSH,REMOTE,get_json,write
from schedule import require,sha,MODEL


def receive(run,group):
    require(re.fullmatch(r"quick[0-9]+",run) and group in FRAMES,"Unknown source")
    require((run,group)!=("quick02","still"),"Invalid control archived separately")
    data,raw,digest=get_json(f"{run}/{group}.json")
    require(data["case"]=="right025" and data["camera"]=="front_left" and data["checkpoint"]==MODEL
            and data["direct_source_camera_offset_m"]==0,"Wrong short-input source")
    check_sampling(data,group)
    groups={(i,c) for i in FRAMES[group] for c in ROLES}
    pending=[]
    media=(GPU/"media").resolve()
    require(media.drive.upper()=="D:","Review media only on D:")
    require(len(data["shots"])==len(groups),"Shot count")
    for row in data["shots"]:
        i,cam=row["raw"],row["role"]
        groups.remove((i,cam))
        name=f"{group}/{cam}/raw{i:03d}.png"
        require(row["file"]==name and 0<row["bytes"]<=1300000 and row["rgb_sha256"] not in row["input_rgb"],"Unexpected shot")
        rel=f"quick/{run}/{name}"
        local=media/rel
        row["file"]="media/"+rel
        if not local.exists():pending.append((row,run+"/"+name,local))
    if pending:
        checks=[f"test ! -L {p} && test $(stat -c %s {p}) -eq {r['bytes']}" for r,p,_ in pending]
        cmd=f"cd {REMOTE} && "+" && ".join(checks)+" && cat "+" ".join(p for _,p,_ in pending)
        content=subprocess.check_output(SSH+[cmd],timeout=190)
        offset=0
        for row,_,target in pending:
            body=content[offset:offset+row["bytes"]]
            require(hashlib.sha256(body).hexdigest()==row["sha256"],"Transfer hash")
            offset+=len(body)
            target.parent.mkdir(exist_ok=True,parents=True)
            write(target,body)
        require(offset==len(content),"Unexpected transfer")
    for row in data["shots"]:
        local=GPU/row["file"]
        require(sha(local)==row["sha256"],"Corrupt PNG")
        with Image.open(local) as image:
            require(image.size==(832,480) and image.mode=="RGB" and
                    hashlib.sha256(np.asarray(image).tobytes()).hexdigest()==row["rgb_sha256"],"RGB digest")
    data.update(verified=True,remote_sha256=digest,run=run)
    summary=json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False).encode()
    p=GPU/"checks"/f"tri_quick_{group}.json"
    if p.exists() and p.read_bytes()!=summary:
        old=json.loads(p.read_bytes())
        archive=GPU/"checks"/f"tri_quick_{old['run']}_{group}.json"
        require(not archive.exists() or archive.read_bytes()==p.read_bytes(),"Retain prior experiment")
        write(archive,p.read_bytes())
    write(p,summary)
    print(group,round(data["elapsed_s"],2),len(data["shots"]),data["metrics"]["advance"],
          data["metrics"]["reasons"],sha(p),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("group",choices=list(FRAMES))
    args=p.parse_args()
    receive(args.run,args.group)
