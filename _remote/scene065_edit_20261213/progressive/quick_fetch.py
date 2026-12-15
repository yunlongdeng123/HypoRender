"""Small reviewed images only, four timestamps. Verify originals, rendered and decoded bytes."""
import hashlib,sys,subprocess,re
from pathlib import Path
import numpy as np
from PIL import Image
from tri_receive import SSH,get_json,REMOTE,MEDIA,META,write,sha,require,MODEL
base=(MEDIA/"quick/qwen").resolve()
ids=(39,58,77,145)
def fetch(todo):
    require(base.drive.upper()=="D:","Use D for media")
    need={}
    for file,r in todo.items():
        src=r["path"]
        require(re.fullmatch("/root/autodl-tmp/_wsjob/[A-Za-z0-9_./-]+[.]png",src) and ".." not in src,"Unexpected path")
        path=base/(file+".png")
        if not path.exists() or sha(path)!=r["sha256"]:need[path]=src
    if need:
        cmd="set -e; for f in "+" ".join(need.values())+'; do test -f "$f" && test ! -L "$f" || exit 1; n=$(stat -c %s "$f"); test "$n" -lt 1350000; echo "$n"; cat "$f";done'
        body=subprocess.check_output(SSH+[cmd],timeout=125)
        for path,src in need.items():
            n,payload=body.split(b"\n",1)
            blob,body=payload[:int(n)],payload[int(n):]
            path.parent.mkdir(exist_ok=True,parents=True)
            file=path.relative_to(base).with_suffix("").as_posix()
            require(hashlib.sha256(blob).hexdigest()==todo[file]["sha256"],"Transfer")
            write(path,blob)
        require(not body,"Extra bytes")
    for file,r in todo.items():
        path=base/(file+".png")
        with Image.open(path) as im:
            require(im.mode=="RGB" and im.size==(832,480) and sha(path)==r["sha256"] and
                    hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==r["rgb_sha256"],"Pixels changed")
    print("verified",len(todo),flush=True)

def main(run):
    if run=="inputs":
        rows,data,_=get_json("quick_qwen01/originals.json")
        assert [r["raw"] for r in rows]==list(ids)
        fetch({k+"/raw%03d"%r["raw"]:r[k] for k in ("native","photo","warp") for r in rows})
        write(META/"tri_quick_originals.json",data)
    elif run=="qwen":
        doc,data,_=get_json("quick_qwen01/composite/complete.json")
        assert doc["verified"] and doc["checkpoint"]==MODEL and [r["raw"] for r in doc["rows"]]==list(ids)
        fetch({"qwen/raw%03d"%r["raw"]:r["source"] for r in doc["rows"]})
        write(META/"tri_quick_composite.json",data)
    else:
        require(re.fullmatch(r"quick[0-9]+",run),"Run")
        doc,data,_=get_json(run+"/matched.json")
        assert doc["control_valid"] and doc["frames"]==list(ids) and doc["steps"]==12 and doc["checkpoint"]==MODEL
        assert doc["composite"]==sha(META/"tri_quick_composite.json") and len(doc["shots"])==20
        todo={}
        for i in ids:
            for role,name in zip(("actual","warp","native","qwen"),("real","warp","native","qwen")):
                shot,=[s for s in doc["shots"] if s["raw"]==i and s["role"]==role]
                src="photo" if role=="actual" else role
                digests=[]
                for folder in (src,"native"):
                    with Image.open(base/folder/f"raw{i:03d}.png") as im:
                        digests.append(hashlib.sha256(np.asarray(im).tobytes()).hexdigest())
                assert shot["input_rgb"]==digests and shot["file"]==f"still/{role}/raw{i:03d}.png"
                todo[f"recam/{name}/raw{i:03d}"]=dict(shot,path=REMOTE+"/"+run+"/"+shot["file"])
        fetch(todo)
        write(META/"tri_quick_matched.json",data)
if __name__=="__main__":main(sys.argv[1])
