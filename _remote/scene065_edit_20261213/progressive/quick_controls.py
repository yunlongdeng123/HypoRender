"""Unedited reference diagnostics on the identical 512 by 160 left-camera crop."""
import numpy as np
from PIL import Image
from pathlib import Path
import quick_seq_score as sc
from tri_run import HERE,read,save,sha,require
def analyze():
    prior=read(HERE/"quick_codec01/codec.json")
    pair,formal,formal_sha=sc.ev.baseline("front_left",0)
    def detect(im,i):
        return sc.shape(sc.detect(np.pad(im,((112,0),(0,0),(0,0))),sc.shaft.ROI[i]))
    by_mode={}
    for index,mode in enumerate(("edge","reflect","four","seven"),1):
        root=HERE/f"quick_seq{index:02d}"
        rec=root/("complete.json" if index==1 else "invalid.json")
        doc=read(rec)
        ref=doc["calls"][0]
        require(ref["role"]=="reference" and doc["indices"]==list(sc.IDS) and doc["region"]==list(sc.BOX)
                and doc["checkpoint"]==sc.MODEL and doc["seed"]==0 and doc["steps"]==12,"Control settings changed")
        rows=[]
        def get(stage,i):
            row,=[r for r in doc["files"] if r["raw"]==i and r["role"]=="reference" and r["stage"]==stage]
            if stage=="inputs":
                actual=pair["rows"][i]
                require(row["source"]==actual["source"]["rgb_sha256"] and
                        row["condition"]==actual["condition"]["rgb_sha256"],"Control changed")
            return sc.png(root/row["file"],row["sha256"],size=sc.BOX[2:])
        for i in sc.shaft.ROI:
            photo=get("inputs",i)
            require(np.array_equal(photo,sc.ev.rgb(pair["rows"][i]["source"])[sc.CROP]),"Cropped photo")
            images=dict(photo=photo,codec=np.asarray(Image.open(HERE/"quick_codec01"/mode/f"raw{i:03d}.png")),
                        recam=get("outputs",i),formal=sc.shaft.pixels(formal["frames"][i])[sc.CROP])
            metrics={}
            for k,img in images.items():
                m=detect(img,i)
                metrics[k]=dict(visible=m["reliable"],rows=m["valid_rows"],mae=sc.ev.mae(img,photo),
                                x=m["x_px"] if m["reliable"] else None)
            rows.append(dict(raw=i,**metrics))
        overview={}
        for k in metrics:
            errors=[abs(r[k]["x"]-r["photo"]["x"]) for r in rows if r[k]["visible"] and r["photo"]["visible"]]
            overview[k]=dict(visible=sum(r[k]["visible"] for r in rows),centre_mae=sc.rnd(np.mean(errors)) if errors else None,
                 mean_mae=sc.rnd(np.mean([r[k]["mae"] for r in rows])))
        by_mode[mode]=dict(rows=rows,stats=overview,run=root.name,sha256=sha(rec),grid=doc["driver"],
                   basic_pass=bool(all(r["mae"]<17 and r["pearson"]>.78 for r in ref["checks"])))
    payload=dict(verified=True,source_35k=sc.MODEL,original_recam_sha256=formal_sha,vae_sha256=prior["vae"],
              script_sha256=sha(__file__),control="same six real frames, no edits",
              probe=dict(steps=12,crop=sc.BOX,raws=list(sc.shaft.ROI),coverage_min=.7),
              original=dict(steps=50,input_shape=[121,480,832],crop_after_generation=True),results=by_mode)
    save(HERE/"quick_codec01/comparison.json",payload)
    for k,v in by_mode.items():print(k,v["stats"])
if __name__=="__main__":analyze()
