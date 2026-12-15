"""CPU-only display exports. Verify 199 inputs and independent timestamps per camera."""
import sys,math
from pathlib import Path
from full_recam import HERE,CAM,MODEL,read,sha,require,immutable,tr,lib
from PIL import Image

def preview(case):
    root=HERE/("full_"+case+"_01")
    proof=read(root/"complete.json")
    require(proof["case"]==case and proof["images"]==597 and proof["verified"] and
            proof["checkpoint"]==MODEL,"Not a complete render")
    folder=root/"display"
    media=folder/"media"
    media.mkdir(parents=True,exist_ok=True)
    plan=read(root/"plan.json")
    codec=tr.CLIPS["recam"]
    videos={}
    for cam in CAM:
        src=root/"native"/case/cam
        require(sha(src/"complete.json")==proof["receipts"][cam],"Native receipt")
        inputs=read(src/"complete.json")["rows"]
        files=[]
        for i,r in enumerate(inputs):
            path=src/f"raw{i:03d}/native.png"
            require(r["raw"]==i and sha(path)==r["files"]["native.png"],"Modified native")
            dst=folder/cam/(f"raw{i:03d}.png")
            dst.parent.mkdir(exist_ok=True)
            with Image.open(path) as im:
                processed=lib.prep.processed(im)
            if not dst.exists():
                tmp=dst.with_suffix(".part")
                processed.save(tmp,"PNG",compress_level=2)
                tmp.replace(dst)
            with Image.open(dst) as im:
                require(im.tobytes()==processed.tobytes(),"Preview mismatch")
            files.append((dst,sha(dst)))
        require(len(files)==199,"Native clip")
        name="r04_"+case+"_"+cam+"_35k"
        meta=media/(name+".json")
        if not meta.exists():immutable(meta,codec.encode(codec.ffmpeg_path(),media,name,[name],{name:files}))
        v=read(meta)
        require(sha(media/v["file"])==v["sha256"] and v["frames"]==199,"Video release")
        videos[cam]=v
        print(case,cam,v["bytes"],flush=True)
    rows=[dict(raw=r["raw"],stamp=r["timestamp_us"],d=r["ego_delta_map_m"],right=r["ego_right_m"],
               gap=r["gap_m"],margin=r.get("min_margin_m"),nearest=r.get("nearest")) for r in plan["rows"]]
    immutable(folder/"manifest.json",dict(checkpoint=MODEL,case=case,plan=sha(root/"plan.json"),
              native=sha(root/"complete.json"),videos=videos,rows=rows))

if __name__=="__main__":
    for case in sys.argv[1:]:
        require(case in ("right10","right025","fixed10"),"Case")
        preview(case)
