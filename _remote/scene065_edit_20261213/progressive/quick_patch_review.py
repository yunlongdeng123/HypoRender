"""Receive only verified outputs from up to 20 small left-view crops."""
import re,sys,json,hashlib,subprocess
from PIL import Image
import numpy as np
from quick_fetch import base,require,MEDIA,META,SSH,REMOTE,MODEL,get_json,write,sha,ids
def receive(run):
    require(re.fullmatch(r"quick[0-9]+",run) and base.drive.upper()=="D:","Wrong run")
    doc,_,digest=get_json(run+"/progress.json")
    require(doc["checkpoint"]==MODEL and doc["repeat"]==121 and doc["selected"]==60
            and doc["steps"]==12 and doc["seed"]==0 and doc["unique_frames_per_call"]==1,"Wrong sampler")
    pairs={}
    download={}
    for r in doc["rows"]:
        i,k=r["raw"],r["role"]
        require(k in ("reference","actual","native","warp","qwen") and i in ids and 0<r["bytes"]<400000,"Unexpected output")
        name=f"{k}/raw{i:03d}.png"
        path=base/"recam"/name.replace("actual/","real/")
        pairs.setdefault(i,{})[k]=r
        if k!="reference":
            hashes=[]
            for source in ("photo" if k=="actual" else k,"native"):
                with Image.open(base/source/f"raw{i:03d}.png") as im:hashes.append(hashlib.sha256(np.asarray(im).tobytes()).hexdigest())
            require(hashes==r["inputs"],"Input roles")
        if not path.exists() or sha(path)!=r["sha256"]:download[path]=(name,r)
    if download:
        files=" ".join(run+"/"+k for k,_ in download.values())
        cmd=f"cd {REMOTE} && for f in {files}; do test ! -L \"$f\" && test $(stat -c %s \"$f\") -lt 400000 || exit 1; done && cat "+files
        body=subprocess.check_output(SSH+[cmd],timeout=80)
        for dest,(name,r) in download.items():
            b,body=body[:r["bytes"]],body[r["bytes"]:]
            require(hashlib.sha256(b).hexdigest()==r["sha256"],"Crop hash")
            dest.parent.mkdir(exist_ok=True,parents=True)
            write(dest,b)
            with Image.open(dest) as im:require(im.size==tuple(r["box"][2:]) and im.mode=="RGB","Crop grid")
        require(not body,"Unexpected payload")
    doc.update(run=run,verified_sha256=digest,verified=True)
    write(META/("tri_"+run+"_patches.json"),json.dumps(doc,indent=1).encode())
    print({i:list(row) for i,row in pairs.items()})
if __name__=="__main__":receive(sys.argv[1])
