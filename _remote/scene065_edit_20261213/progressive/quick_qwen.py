"""Two fixed-reference left-camera layers. Never submit a full sequence."""
import sys,os
from pathlib import Path
S1="/root/autodl-tmp/envs/drivingeditor/bin/python"
if __name__=="__main__" and sys.executable!=S1:
    os.execv(S1,[S1,"-Bu",*sys.argv])
import shutil
from PIL import Image
import tri_a3 as prior
import tri_qwen_speed as speed
from tri_run import HERE,MODEL,read,save,sha,require,LEASE,q

def main(key,*tasks):
    top=HERE/"quick_qwen01"
    out=top/key
    out.mkdir(exist_ok=False)
    base,_,_=prior.template()
    base.update(references={},jobs=[])
    for name in tasks:
        require(name in ("a10","39","58","77","145"),"Not a selected still")
        car=name=="a10"
        layer="a10" if car else "static"
        raw=145 if car else int(name)
        f=top/("vehicle" if car else "static")
        proof=f/("manifest.json" if car else "complete.json")
        data=read(proof)
        if car:
            require(data["checkpoint"]==MODEL and data["reference_raw"]==146,"a10 binding")
            inp,ref=f/"input.png",f/"reference.png"
            require(sha(inp)=="d4222688cb697d25e9c0293b01833530d6be94af236f6f9cbe44d3d844104ee7" and sha(ref)=="b75950cc8c7bdf54f9663dc159227fe68becc22d916c85b216a2d1b74611d881","a10 inputs")
        else:
            row,=[r for r in data["rows"] if r["raw"]==raw]
            inp,ref=Path(row["primary"]),Path(data["reference"])
            require(sha(inp)==row["sha256"] and sha(ref)==data["reference_sha256"],"static inputs")
        fixed=f"{layer}_reference.png"
        main=f"{layer}_{raw:03d}.png"
        shutil.copyfile(inp,out/main)
        shutil.copyfile(ref,out/fixed)
        base["references"][layer]=fixed
        base["jobs"].append(dict(group="C",window=f"{layer}{raw}",raw=raw,layer=layer,primary=main,prompt=data["prompt"],
            output=f"groups/C/{layer}/raw{raw:03d}.png",bypass=None,
            new_source_binding=dict(camera="front_left",fixed_reference_sha256=sha(ref),input_sha256=sha(inp),proof=sha(proof))))
    save(out/"manifest.json",base)
    save(out/"prepared.json",dict(manifest_sha256=sha(out/"manifest.json"),driver=sha(__file__)))
    session=out/"session"
    session.mkdir()
    with LEASE.open("rb") as lease:
        q.lock(lease)
        speed.invoke(out,len(tasks),session)
    for j in base["jobs"]:
        f=out/j["output"]
        with Image.open(f) as im,Image.open(out/j["primary"]) as x:
            require(im.size==x.size and im.mode in ("RGB","RGBA"),"Unexpected output")
            print(j["layer"],j["raw"],im.size,sha(f),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
