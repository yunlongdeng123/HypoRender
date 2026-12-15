"""Prepare small unedited crops; run on AutoDL with 'export' then Windows with 'receive'."""
from pathlib import Path
from PIL import Image
import json,sys,hashlib,subprocess
from schedule import HERE,require,sha,MODEL
def export():
    import quick_seq_score as s
    import numpy as np
    from tri_run import read,save
    top=HERE/"quick_codec01"
    control=read(top/"comparison.json")
    pair,formal,pin=s.ev.baseline("front_left",0)
    require(pin==control["original_recam_sha256"],"Unedited stream changed")
    records=[]
    for i in s.IDS:
        photo=s.ev.rgb(pair["rows"][i]["source"])[s.CROP]
        require(np.array_equal(photo,np.asarray(Image.open(HERE/f"quick_seq01/inputs/actual/raw{i:03d}.png"))),"Exposure")
        whole=top/"official"/f"raw{i:03d}.png"
        whole.parent.mkdir(exist_ok=True)
        original=s.shaft.pixels(formal["frames"][i])[s.CROP]
        if not whole.exists():Image.fromarray(original).save(whole)
        require(np.array_equal(original,np.asarray(Image.open(whole))),"Original drift")
        for key,path in [("official",whole),("edge",top/"edge"/whole.name)]:
            records.append(dict(key=key,raw=i,bytes=path.stat().st_size,sha256=sha(path)))
    save(top/"review.json",dict(files=records,comparison=sha(top/"comparison.json"),checkpoint=MODEL))
def receive():
    from tri_receive import MEDIA,META,SSH,REMOTE,get_json,write
    base=(MEDIA/"quick/seq/outputs").resolve()
    d,raw,_=get_json("quick_codec01/review.json")
    require(base.drive.upper()=="D:" and d["checkpoint"]==MODEL and d["comparison"]==sha(META/"tri_quick_controls.json"),"Identity")
    names=[f"{k}/raw{i:03d}.png" for i in range(48,65) for k in ("official","edge")]
    require(len(d["files"])==len(names) and all(0<r["bytes"]<260000 and n==r["key"]+"/raw%03d.png"%r["raw"]
        for n,r in zip(names,d["files"])),"Review selection")
    files=" ".join(names)
    cmd=f'cd {REMOTE}/quick_codec01 && for f in {files}; do test ! -L "$f" && test $(stat -c %s "$f") -lt 260000 || exit 1;done && cat '+files
    content=subprocess.check_output(SSH+[cmd],timeout=120)
    for n,r in zip(names,d["files"]):
        data,content=content[:r["bytes"]],content[r["bytes"]:]
        require(hashlib.sha256(data).hexdigest()==r["sha256"],"Hash")
        path=base/n
        path.parent.mkdir(exist_ok=True,parents=True)
        write(path,data)
        with Image.open(path) as im:
            require(im.mode=="RGB" and im.size==(512,160),"Grid")
    require(not content,"Trailing data")
    write(META/"tri_quick_control_review.json",raw)
    print("Verified",len(names),"control images")
if __name__=="__main__":
    if sys.argv[1:] == ["export"]:export()
    elif sys.argv[1:] == ["receive"]:receive()
    else:raise ValueError("Use export or receive")
