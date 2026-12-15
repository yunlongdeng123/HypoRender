"""Recompose the right view from the same 35K exposures and C predictions.

Use only the physical mask and current-frame RGB. Reuse the other two streams
with their original absolute paths and receipts. No GPU or network operations.
"""
from pathlib import Path
from copy import deepcopy
import os
import cv2
import numpy as np
from PIL import Image
import tri_a3 as old
from tri_a3 import CASE, check, handoff, s, sha, read, require, pixels, q, adapter
from tri_a3_surface import smooth
from tri_audit_vision import half

CAM="front_right"
SRC=s.HERE/"gpu_runs/delete_a3_full01"
DST=s.HERE/"gpu_runs/delete_a3_full02"
ORIG=SRC/"tri_a3_01"
OUT=DST/"tri_a3_02"


def tight(native,base,was,original):
    """Keep the prior edit exactly on the footprint. Taper only in the unchanged margin."""
    edited=np.max(abs(native.astype('i2')-base),axis=-1)
    core=(edited>=3)|was
    keep=(edited>0)|was
    d=cv2.distanceTransform((~core).astype('uint8'),cv2.DIST_L2,5)
    w=np.maximum(smooth((12.-d)/9.),keep)
    result=np.rint(native+(original.astype('f')-native)*w[...,None]).astype('uint8')
    require(np.array_equal(result[keep],original[keep])
            and not ((original==native)&(result!=native)).any()
            and not ((result!=native).any(2)&(~keep)&(d>=12.)).any(),"Footprint or boundary")
    return result


def mirror(rel):
    x,y=SRC/rel,DST/rel
    require(x.is_file() and x.resolve()==x and y.resolve()==y,"Non-local replay path")
    y.parent.mkdir(parents=True,exist_ok=True)
    if not y.exists():
        os.link(x,y)
    require(x.samefile(y),"Expected immutable linked input")


def thumb(y):
    m=np.asarray(Image.fromarray(y).resize((832,555),Image.Resampling.BILINEAR))[38:518]
    return half(half(m))


def run():
    seq,table,_=check.inputs(SRC)
    first=read(ORIG/"summary.json")
    before=read(ORIG/"paired.json")
    require(first["verified"] and first["checkpoint"]==s.MODEL and
            sha(ORIG/"paired.json")==first["paired_sha256"] and
            seq["native_sha256"]==before["native_sha256"],"Original summary")
    for rel in ("binding.json","status.json","complete.json"):
        mirror(rel)
    for f in sorted((SRC/"native"/CASE).rglob("*")):
        if f.is_file():
            mirror(f.relative_to(SRC))
    for cam in ("front_left","front"):
        for rel in ("stream.json","video.json",f"media/{CASE}_{cam}_recam.mp4"):
            mirror(Path("tri")/cam/rel)
        mirror(Path("outputs")/CASE/(cam+".json"))
    for f in (SRC/"outputs"/CASE/"qwen/front").iterdir():
        if f.is_file():
            mirror(f.relative_to(SRC))
    OUT.mkdir(exist_ok=True)
    write=lambda name,doc:old.immutable(OUT/name,doc,True)
    dest=DST/"outputs"/CASE/"qwen"/CAM
    dest.mkdir(parents=True,exist_ok=True)
    parent=SRC/"outputs"/CASE/"qwen"
    doc={cam:read(parent/cam/"complete.json") for cam in ("front",CAM)}
    require(all(sha(parent/c/"complete.json")==first["streams"][c]["complete_sha256"] and
            d["paired_sha256"]==first["paired_sha256"] for c,d in doc.items())
            and old.paired_rows(seq,doc)==before["pairs"],"Original exposures")
    plan=dict(parent=sha(ORIG/"summary.json"),code=sha(__file__),method="native_difference_and_owner_taper",
              full_radius=3,outer_radius=12,source=sha(parent/CAM/"complete.json"))
    write("binding.json",plan)
    tag=adapter._catalog()["a3"]
    tags=read(adapter.ROOT/"registry.json")["aliases"]
    control=tags["a17"]["tag"]
    orig_rgb=[]
    src_rgb=[]
    native_rgb=[]
    sample=[]
    changed_pixels=0
    for i,r in enumerate(doc[CAM]["rows"]):
        key=f"raw{i:03d}"
        d=DST/"native"/CASE/CAM/key
        ins=table[CAM][i]
        orig=parent/CAM/(key+".png")
        require(Path(r["path"])==orig and sha(orig)==r["sha256"] and
            all(sha(d/f)==ins["files"][f] for f in ("base.png","native.png","base_owner.png","owner.png")),
            "Input changed")
        native,base,owners,target=[pixels(d/f,mode) for f,mode in
            (("native.png","RGB"),("base.png","RGB"),("base_owner.png","L"),("owner.png","L"))]
        x=pixels(orig,"RGB")
        y=tight(native,base,owners==tag,x)
        changes=(x!=y).any(2)
        require(not (changes&(target!=0)).any() and not (target==tag).any()
                and (r["route"]=="static_c_visible_road" or np.array_equal(y,native)),"Dynamic edit")
        changed_pixels+=int(changes.sum())
        if i in (59,70,90,125,127,150,152):
            sample.append(dict(raw=i,a3_before=int((owners==tag).sum()),a3_after=int((target==tag).sum()),
                 a17_before=int((owners==control).sum()),a17_after=int((target==control).sum()),
                 a17_lower_right=int((target[235:,260:]==control).sum()),
                 owners_sha256=sha(d/"owner.png"),outside_changed=int(changes.sum())))
        if i>=124:
            orig_rgb.append(thumb(x))
            src_rgb.append(thumb(y))
            native_rgb.append(thumb(native))
        path=dest/(key+".png")
        if not path.exists():
            old.write_png(path,y,True)
        digest=old.write_png(path,y,False)
        r.update(parent_sha256=r["sha256"],path=str(path),sha256=digest,rgb_sha256=q.pixel_sha(y),
                 trimmed_pixels=int(changes.sum()))
        if r["route"]=="static_c_visible_road":
            actual=(y!=native).any(2)
            r.update(changed=int(actual.sum()),outside_native_delta=int((actual&(base==native).all(2)).sum()),
                refined_rgb=r["rgb_sha256"],recam_input_rgb=check.prep.rgb_sha(check.prep.processed(Image.fromarray(y))))
    paired=deepcopy(before)
    paired.update(pairs=old.paired_rows(seq,doc),parent_sha256=first["paired_sha256"],refinement=plan)
    require(all(a["front"]==b["front"] and a["timestamp_us"]==b["timestamp_us"]
                for a,b in zip(paired["pairs"],before["pairs"])),"Different front")
    write("paired.json",paired)
    summary=deepcopy(first)
    summary.update(paired_sha256=sha(OUT/"paired.json"),original_front_paired_sha256=first["paired_sha256"])
    doc[CAM].update(paired_sha256=summary["paired_sha256"],refinement=plan)
    old.immutable(dest/"complete.json",doc[CAM],True)
    summary["streams"][CAM]["complete_sha256"]=sha(dest/"complete.json")
    steps=handoff.run(DST,seq,True)
    write("handoff.json",steps)
    def rms(arr):
        return float(np.sqrt(np.mean(np.diff(np.stack(arr),axis=0)**2)))
    raw,post=[read(SRC/"tri"/f) for f in ("audit.json","align04/audit.json")]
    require(raw["verified"] and post["verified"] and not post["accepted"]
            and post["raw_audit_sha256"]==sha(SRC/"tri/audit.json"),"Need failed baseline")
    stream=read(SRC/"tri"/CAM/"stream.json")
    review=dict(**plan,changed_pixels=changed_pixels,owner_probe=sample,probe_box_xyxy=[260,235,480,320],
        first_raw=124,last_raw=198,resolution=[208,120],native_rms=rms(native_rgb),before_rms=rms(orig_rgb),
        after_rms=rms(src_rgb),audit_sha256=sha(SRC/"tri/audit.json"),sync_alerts=len(raw["sync_failures"]),
        post_sha256=sha(SRC/"tri/align04/audit.json"),post_alerts=len(post["sync_failures"]),
        discarded_stream=sha(SRC/"tri"/CAM/"stream.json"),discarded_cuda_s=[w["cuda_s"] for w in stream["windows"]],
        smoke_s=stream["smoke_seconds"],reused_predictions=doc[CAM]["calls"])
    require(review["before_rms"]>review["after_rms"] and review["reused_predictions"]==135,"Boundary regression")
    write("review.json",review)
    summary.update(handoff_sha256=sha(OUT/"handoff.json"),temporal=steps["summary"],
                   refinement_sha256=sha(OUT/"review.json"))
    write("summary.json",summary)
    print("ready",sha(OUT/"summary.json"),review["before_rms"],review["after_rms"],flush=True)


if __name__=="__main__":
    run()
