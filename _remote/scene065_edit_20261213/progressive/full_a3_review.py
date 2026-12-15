"""Recheck the earlier false white paint support using the released R13 PNG."""
import json
import subprocess
import numpy as np
from PIL import Image
from tri_receive import META,MEDIA,SSH,REMOTE,get_json,sha,write,require
from line_audit import measure, WEIGHTS

def pixels(file,h):
    require(file.is_file() and sha(file)==h,"Wrong file "+str(file))
    with Image.open(file) as im:
        return np.asarray(im.convert("RGB"))

def evaluate():
    source=json.loads((META/"a3_pair.json").read_bytes())
    item,=[p for p in source["pairs"] if p["raw"]==90]
    p=item["front_right"]
    log=pixels(MEDIA/"log_front_right_090.png",p["log_sha256"])
    original=pixels(MEDIA/"delete_a3_front_right_090.png",p["native_sha256"])
    proposal=pixels(MEDIA/p["qwen"]["file"],p["qwen"]["sha256"])
    problem=measure(log,original,proposal,return_mask=True)
    require(problem.sum()==1569,"Changed original support")
    root="gpu_runs/delete_a3_full02/tri"
    audit,_,h=get_json(root+"/align04/audit.json")
    rows,_,proof=get_json(root+"/align04/front_right/frames.json")
    require(audit["accepted"] and audit["aligned"]["front_right"]==proof and audit["case"]=="delete_a3","Release")
    item=rows["rows"][90]
    require(item["path"]==REMOTE+"/"+root+"/align04/front_right/raw090.png" and item["raw"]==90,"Shifted index")
    dst=MEDIA/"r04_preview/a3_right090.png"
    require(dst.resolve().drive.upper()=="D:","Media drive")
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        path=item["path"]
        body=subprocess.check_output(SSH+["test ! -L "+path+" && test $(stat -c %s "+path+") -lt 2000000 && cat "+path],timeout=60)
        write(dst,body)
    img=pixels(dst,item["sha256"])
    require(img.shape==(480,832,3),"Shape")
    def condition(a,nearest=False):
        mode=Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
        return np.asarray(Image.fromarray(a).resize((832,555),mode))[38:518]
    mask=condition(problem.astype("uint8"),True).astype(bool)
    base=condition(original)
    output={}
    for name,x in [("original",base),("rejected",condition(proposal)),("aligned",img)]:
        y=x@WEIGHTS
        eligible=(y>=125)&((y-base@WEIGHTS)>=35)&(np.ptp(x,axis=-1)<=45)
        output[name]=dict(white=int((eligible&mask).sum()),mean=round(float(y[mask].mean()),3))
    report=dict(raw=90,camera="front_right",region_480=int(problem.sum()),region_832=int(mask.sum()),
                scope="Original two false bands projected by nearest pixel centres. Pixel counts only.",
                criteria=dict(min_luma=125,min_gain=35,max_range=45),
                native_sha256=p["native_sha256"],proposal_sha256=p["qwen"]["sha256"],
                recam_sha256=item["sha256"],audit_sha256=h,measures=output)
    write(META/"tri_full_a3_final.json",json.dumps(report,indent=2).encode())
    print(output,"pixels",mask.sum())
if __name__=="__main__":evaluate()
