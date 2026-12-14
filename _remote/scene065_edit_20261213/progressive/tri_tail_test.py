"""Test whether identical tail images imply identical ReCam output across different histories."""
import json
import itertools
import numpy as np
from pathlib import Path
from tri_audit import png, sha, read, require, MODEL


def test():
    xs={}
    root=Path(__file__).parent.resolve()
    baseline=read(root.parents[2]/"S1_front3_recam199_20261211/recam/pairs/keep/CAM_FRONT/w078_198.json")
    traces={}
    params=None
    for trial,name in (("step01","slow2"),("step01","fast2"),("matrix_speed_01","slow4"),("matrix_speed_01","fast4")):
        where=root.parent/"ego/gpu_runs"/trial/"recam"/name/"front/native/78"
        src=where/"inputs/pair.json"
        cert=where/"formal/complete.json"
        d=read(cert)
        pin=d["identity"]
        raw=read(src,pin["pair_sha256"])
        keys=("dependencies","steps","seed","camera","method","offset_m","raw_start","checkpoint_sha256")
        if params is None:
            params={k:pin[k] for k in keys}
        require(all(pin[k]==v for k,v in params.items()) and pin["checkpoint_sha256"]==MODEL and
                d["phase"]=="formal" and pin["steps"]==50 and len(d["frames"])==121 and pin["seed"]==0,"Different sampler")
        matches=[]
        out=[]
        for i,(row,old,f) in enumerate(zip(raw["rows"],baseline["rows"],d["frames"]),78):
            require(row["raw"]==i==old["raw"] and row["source"]==row["condition"] and f["key"]==f"raw{i:03d}","Clock")
            if row["source"]["rgb_sha256"]==old["condition"]["rgb_sha256"]:
                matches.append(i)
                require(sha(row["source"]["path"])==row["source"]["sha256"],"Missing source")
                out.append(png(f["path"],f["sha256"]))
        require(matches==list(range(108,199)),"Wrong tail")
        traces[name]=dict(receipt=sha(cert),pair=sha(src))
        xs[name]=out
    comparisons={}
    for a,b in itertools.combinations(xs,2):
        rows=[]
        for i,(x,y) in enumerate(zip(xs[a],xs[b]),108):
            diff=abs(x.astype(np.int16)-y)
            rows.append(dict(raw=i,mae=float(diff.mean()),pixels_above_15=float((diff.max(2)>15).mean())))
        comparisons[a+"__"+b]=dict(identical=sum(d["mae"]==0 for d in rows),
            mean=float(np.mean([d["mae"] for d in rows])),last=float(np.mean([d["mae"] for d in rows[-10:]])),rows=rows)
    print(json.dumps(dict(checkpoint=MODEL,identical_tail_raw=[108,198],inputs=traces,comparisons=comparisons)))


if __name__=="__main__":
    test()
