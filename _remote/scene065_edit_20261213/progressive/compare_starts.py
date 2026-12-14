"""Check whether offline sampling changes the identical prefix of the two a9 starts."""
import json
import numpy as np
from PIL import Image
from schedule import HERE, MODEL, require, sha
from pathlib import Path

def read(f):
    return json.loads(f.read_bytes())

def case_data(c,root=None):
    if root is None:
        root=HERE/"gpu_runs"/(c+"_full01")
    done=read(root/"recam_complete.json")
    target=root/"outputs"/c/"front.json"
    require(done["joined"]==sha(target) and done["verified"] and done["case"]==c,"Missing formal join")
    joined=read(target)
    require(joined["checkpoint"]==MODEL and joined["first_of_second"]==99 and joined["fps"]==10,"Join order")
    base=root/"native"/c/"front"
    require(sha(base/"complete.json")==read(root/"complete.json")["receipts"]["front"],"Invalid source")
    native=read(base/"complete.json")["rows"]
    w={}
    for start in (0,78):
        part=root/"recam"/c/"front"/"native"/str(start)/"formal/complete.json"
        require(done["formal"][str(start)]==sha(part),"Mismatched window")
        proof=read(part)
        require(proof["identity"]["steps"]==50 and proof["identity"]["seed"]==0,"Budget")
        w[start]={i+start:v for i,v in enumerate(proof["frames"])}
    for i,row in enumerate(joined["rows"]):
        require(row["raw"]==i==native[i]["raw"] and w[0 if i<99 else 78][i]["sha256"]==row["sha256"],
                "Changed raw or window")
    return native,w

def image(f):
    path=Path(f["path"])
    require(sha(path)==f["sha256"],"Frame mismatch")
    with Image.open(path) as im:
        return np.array(im,dtype=np.int16)

def main():
    a,b=case_data("creep05"),case_data("creep10")
    same=[i for i in range(199) if a[0][i]["rgb"]==b[0][i]["rgb"]]
    require(same==list(range(131)),"Unexpected matched native prefix")
    changes={}
    for start in [0,78]:
        values=[]
        for i in range(start,start+121):
            f,g=[c[1][start][i] for c in (a,b)]
            delta=np.abs(image(f)-image(g))
            require((not np.any(delta))==(f["rgb_sha256"]==g["rgb_sha256"]),"Pixel identity mismatch")
            values.append(float(delta.mean()))
        changes[start]=values
    def segment(start,i,j):
        s=np.array(changes[start][i-start:j-start+1])
        return dict(raw=[i,j],count=len(s),identical=int((s==0).sum()),
                mean=round(float(s.mean()),6),maximum=round(float(s.max()),6),peak_raw=int(s.argmax())+i)
    return dict(verified=True,checkpoint=MODEL,cases=["creep05","creep10"],script=sha(__file__),
                same_native_through=130,first_native_difference=131,cut=99,
                window_a=segment(0,0,120),before_cut=segment(0,0,98),overlap_pre_cut=segment(78,78,98),
                joined_matched=segment(78,99,130),motion=segment(78,131,160),hold=segment(78,161,198),
                per_window_mae={k:[round(n,6) for n in v] for k,v in changes.items()})

if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False,indent=1))
