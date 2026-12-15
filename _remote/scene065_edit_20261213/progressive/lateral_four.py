"""Four disconnected left-camera source checks. Run in lateral_four01, CPU only."""
import os
import sys
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
import lateral_assess as pole
import lateral_quality as flow
from tri_observation import sha, read, png, require, NATIVE, digest
from tri_audit import processed

cv2.setNumThreads(1)
RAW = (39,58,77,145)
CASE = "right025/front_left"
NAMES = ("native","photo","warp","taper")


def taper(rgb,condition,valid):
    # 2-pixel transition entirely inside verified same-camera support.
    if valid.all():
        return rgb
    weight=np.minimum(cv2.distanceTransform(valid.astype("uint8"),cv2.DIST_L2,5)/3,1)
    return np.rint(condition+(rgb.astype(float)-condition)*weight[...,None]).astype("uint8")


def seam(rgb,valid):
    edges=[]
    for axis in (0,1):
        cross=np.diff(valid,axis=axis)
        e=abs(np.diff(rgb.astype(float),axis=axis)).mean(2)
        edges.append(e[cross])
    a=np.concatenate(edges)
    return dict(n=len(a),mae=pole.rnd(a.mean()),p90=pole.rnd(np.percentile(a,90))) if len(a) else None


def run():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    base=ROOT/"lateral_warp02"/CASE
    pin="39cb598d8f8386f7dcb7596243b11e6b40207b252c6a58090b2975546e7b6d17"
    manifest=read(base/"complete.json",pin)
    require(manifest["verified"] and manifest["frames"]==199,"Missing source release")
    pairs={k:read(ROOT/"lateral_surface02"/CASE/k/"pair.json",v)
           for k,v in manifest["pairs_sha256"].items()}
    native=ROOT/"gpu_runs/right025_full01/native"/CASE
    preview=Image.new("RGB",(4*314+62,4*220+26),"#121820")
    labels=ImageDraw.Draw(preview)
    rows=[]
    for j,raw in enumerate(RAW):
        start=0 if raw<121 else 78
        pair=pairs[str(start)]["rows"][raw-start]
        item=manifest["rows"][raw]
        path=native/f"raw{raw:03d}"
        rec=read(path/"receipt.json")
        require(pair["raw"]==rec["raw"]==item["raw"]==raw and pair["ego_delta_m"]==rec["edit"]["ego_delta"]
                and item["photo_sha256"]==pair["source"]["sha256"]
                and item["condition_sha256"]==pair["condition"]["sha256"],"Exposure drift")
        original,target=[processed(png(path/name,rec["files"][name],size=NATIVE)) for name in ("base.png","native.png")]
        photo,condition,warp=map(pole.pixels,(pair["source"],pair["condition"],item["source"]))
        valid=(png(base/"mask"/(path.name+".png"),item["mask_sha256"],True)>0 if not pair["same_pose"]
               else np.ones((480,832),bool))
        tuned=taper(warp,condition,valid)
        require(np.array_equal(tuned[~valid],condition[~valid])
                and (raw!=145 or np.array_equal(photo,tuned)),"Identity or occlusion changed")
        images=dict(native=target,photo=photo,warp=warp,taper=tuned)
        row=dict(raw=raw,offset_m=pole.rnd(np.linalg.norm(pair["ego_delta_m"])),
                 photo_support=item["photo_fraction"],lidar_warp=item.get("photo_tracks"),
                 changed_by_taper=int(np.any(tuned!=warp,axis=2).sum()),methods={})
        labels.text((3,j*220+112),f"raw{raw:03d}",fill="white")
        if raw==58:
            pole_photo=pole.tracks(photo,155)[0]
            expected=pole.tracks(target,155)[0]-pole.tracks(original,155)[0]
        for k,(name,im) in enumerate(images.items()):
            before=original if name=="native" else photo
            motion=flow.evaluate(original,target,before,im,"front_left",raw)
            motion.pop("pole")
            g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
            grad=np.hypot(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1))/8
            d=dict(motion=motion,boundary=seam(im,valid),gradient=pole.rnd(grad.mean()),
                   rgb_sha256=digest(im.tobytes()),photo_identical=bool(np.array_equal(im,photo)))
            if raw==58:
                track=pole.tracks(im,155)
                disp=track[0]-pole_photo
                d["shaft"]=dict(dx_photo_px=pole.rnd(np.nanmedian(disp)),
                    retention=pole.rnd(np.nanmedian(disp/expected)),**pole.morphology(track))
            row["methods"][name]=d
            tile=Image.fromarray(im)
            if raw==58:
                tile=tile.crop((0,160,310,376))
            elif raw==145:
                tile=tile.crop((522,203,832,419))
            else:
                tile=tile.resize((310,179),Image.Resampling.LANCZOS)
            preview.paste(tile,(63+k*314,26+j*220))
            if j==0:
                labels.text((65+k*314,6),name,fill="white")
        rows.append(row)
        print(raw,[(k,d["motion"]["retention"],d["boundary"] and d["boundary"]["p90"],
                     d.get("shaft",{}).get("step_px")) for k,d in row["methods"].items()])
    dest=HERE/"preview.png"
    report=HERE/"report.json"
    require(not dest.exists() and not report.exists(),"Fresh directory only")
    preview.save(dest)
    out=dict(verified=True,recam=False,frames=4,case="right025",camera="front_left",
             scope="Independent stills. Native motion is the reference, not a scored prediction. No temporal test.",
             masks="Same 832x480 support boundary for all arms. Taper blends two interior pixels toward condition.",
             source_sha256=pin,script_sha256=sha(__file__),preview_sha256=sha(dest),rows=rows)
    report.write_text(json.dumps(out,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    run()
