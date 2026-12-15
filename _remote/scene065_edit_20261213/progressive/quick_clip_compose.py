"""Independent static C -> native visible composition -> ReCam canvas.

Use drivingeditor Python -Bu on CPU. --check-inputs exercises all 17 native
identities and raw058 against its first prediction without writing a release.
--check-call RAW verifies one completed call during the parent session. The
default additionally requires a successful session and all 16 new predictions.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

import quick_clip_inputs as source
from quick_clip_inputs import HERE, TOP, JOB, RAW, CALLS, prev
from tri_observation import read, png, sha, digest, require, NATIVE, MODEL

PRED, OUT = TOP/"pred",TOP/"composite"
STATIC = "920ec89f54be96a11752e5e802b663eff046081d697e469597127b005c1e6e3a"
REPLAY = "1c0369bf935357fc300a02717fcebcdd735df5df213ce8d50b62a620c841d5b9"
FIRST = "a2dbcfa63081405b959776a7ed1d65ebdfbd1a70b9e51f94d0122a006e4e7cf3"
BG=prev.background


def inputs():
    require(sha(BG.__file__)=="0eb543051804e80ae1c1386b7f7375f51f22c2bcbc97891bb6c3b081423ff888"
            and source.audit()==read(JOB/"replay.json",REPLAY),"Frozen static input replay")
    return read(JOB/"complete.json",STATIC)


def plan(data,finished):
    prepared = read(PRED/"prepared.json")
    start = read(PRED/"session/start.json")
    driver = HERE/"tri_qwen_kernel.py"
    require(prepared["driver"]==sha(HERE/"quick_clip_qwen.py")
            and prepared["manifest_sha256"]=="e02c26a29cd7a1b835a49fef807a489bd4c271869245e10293233ef4d7688489"
            and start["prepared_sha256"]==sha(PRED/"prepared.json")
            and start["driver_sha256"]==sha(driver)=="1ec68f400aa340ae4c985186a9e3189acb1d0c13c2260c08e193c7ef3b6a2150"
            and start["command"][2:9]==[str(driver),"--run",str(PRED),"--group","C","--limit","16"],
            "Changed inference driver")
    manifest = read(PRED/"manifest.json",prepared["manifest_sha256"])
    require(manifest["checkpoint_sha256"]==data["checkpoint"]==MODEL and manifest["history_disabled"]
            and not manifest["compose_after_prediction"] and manifest["seed"]==42
            and manifest["num_inference_steps"]==40 and manifest["model_recipe"]==data["model_recipe"]
            and manifest["sampling"]==data["sampling"]
            and sorted(j["raw"] for j in manifest["jobs"])==list(CALLS),"Expected 16 new C calls")
    ref = PRED/manifest["references"]["static"]
    require(sha(ref)==data["reference_sha256"]==sha(JOB/"reference.png")
            and data["reference_raw"]==70 and 70 not in RAW,"Static reference identity")
    if finished:
        end = read(PRED/"session/end.json")
        require(end["exit_code"]==0 and end["dry_run_sha256"]==sha(PRED/"checks/C_dry_run.json")
                and end["profile_sha256"]==sha(PRED/"session/memory.jsonl"),
                "Incomplete Qwen inference")
    return manifest


def load_prediction(row,manifest,data):
    i=row["raw"]
    if i==58:
        rgb,call=prev.prediction(58,"static")
        require(call==read(JOB/"replay.json",REPLAY)["reuse"] and
                call["primary_sha256"]==row["sha256"] and
                call["reference_sha256"]==data["reference_sha256"],"Changed first-screen raw058")
        return rgb,call
    job,=[j for j in manifest["jobs"] if j["raw"]==i]
    binding=job["new_source_binding"]
    inp,ref=PRED/job["primary"],PRED/manifest["references"]["static"]
    path=PRED/job["output"]
    meta=path.with_suffix(".json")
    require(path==PRED/f"groups/C/static/raw{i:03d}.png" and path.resolve(strict=True)==path
            and job["group"]=="C" and job["layer"]=="static" and job["bypass"] is None
            and job["prompt"]==data["prompt"] and binding["camera"]=="front_left"
            and binding["proof"]==STATIC and binding["input_sha256"]==row["sha256"]==sha(inp)
            and binding["fixed_reference_sha256"]==data["reference_sha256"]==sha(ref),
            "Frame, source or fixed reference mismatch")
    status=read(meta)
    call=status["effective_call"]
    require(status["status"]=="prediction_complete" and status["job"]==call["job"]==job
            and status["raw_prediction_before_postprocessing"] is True
            and call["prompt"]==data["prompt"] and not call["history_candidates"]
            and not call["history_fallback_to_C"]
            and call["ordered_images"]==[dict(role="current_geometry",path=job["primary"]),
                 dict(role="fixed_appearance",path=manifest["references"]["static"])]
            and status["num_steps"]==len(status["timesteps"])==call["num_inference_steps"]==40
            and call["seed"]==42 and all(call[k]==manifest[k] for k in ("sampling","model_recipe"))
            and np.isfinite(status["timesteps"]).all() and np.all(np.diff(status["timesteps"])<0)
            and status["seconds"]>0,"C prediction metadata")
    with Image.open(inp) as first,Image.open(ref) as second,Image.open(path) as image:
        require(call["actual_image_metadata"]==[dict(mode=x.mode,size=list(x.size)) for x in (first,second)]
                and image.mode=="RGBA" and image.size==first.size==(1536,1024)
                and image.format=="PNG","Unexpected Qwen grid")
        alpha=list(image.getchannel("A").getextrema())
        rgb=np.array(image.convert("RGB"),dtype=np.uint8)
    return rgb,dict(run="pred",raw=i,layer="static",receipt_sha256=sha(meta),
                    manifest_sha256=sha(PRED/"manifest.json"),primary_sha256=sha(inp),
                    reference_sha256=sha(ref),prediction_sha256=sha(path),rgb_sha256=digest(rgb.tobytes()),
                    discarded_alpha=alpha,seconds=status["seconds"],steps=40,seed=42)


def frame(row,manifest,data,identity=False):
    i=row["raw"]
    require(i in RAW and not (i==58 and identity),"Unexpected request")
    folder=prev.NATIVE_ROOT/f"raw{i:03d}"
    rec=read(folder/"receipt.json",row["receipt_sha256"])
    actual=prev.quick.bindings(i)["actual"]
    cond=actual["condition"]
    require(actual["target_T"]==rec["camera"] and actual["raw"]==rec["raw"]==i
            and rec["exposure"]==row["exposure"] and not actual["same_pose"],"Wrong view")
    primary=png(row["primary"],row["sha256"],size=(1536,1024))
    pred,call=(primary,None) if identity else load_prediction(row,manifest,data)
    path=JOB/f"raw{i:03d}_layers.npz"
    require(sha(path)==row["layers_sha256"],"Stale contributions")
    with np.load(path,allow_pickle=False) as z:
        layers={k:z[k] for k in z.files}
    native=layers["native"]
    require(np.array_equal(native,png(folder/"native.png",row["native_sha256"],size=NATIVE))
            and np.array_equal(layers["owner"],png(folder/"owner.png",rec["files"]["owner.png"],True,NATIVE))
            and np.array_equal(prev.canvas(native),png(cond["path"],cond["sha256"]))
            and digest(prev.canvas(native).tobytes())==cond["rgb_sha256"],"Native condition changed")
    # Keep the four-frame interface frozen. Use the same C arithmetic and
    # rebase its signed correction onto the original GPU quantisation.
    full,_=BG.visible_transfer(layers,BG.aligned_delta(pred,primary))
    delta=BG.rgb8(full).astype(np.int16)-BG.rgb8(layers["rgb_linear"])
    protected=layers["owner"]!=0
    delta[protected]=0
    result=np.clip(native+delta,0,255).astype("uint8")
    changed=np.any(result!=native,axis=2)
    require(not (changed&protected).any() and not (changed&(layers["static_visible"]<=0)).any()
            and not (layers["owner"]==11).any() and (not identity or not changed.any()),"Owner leak")
    image=prev.canvas(result)
    if identity:
        return image,dict(raw=i,changed=0)
    base=png(folder/"base.png",rec["files"]["base.png"],size=NATIVE)
    photo=BG.pole.pixels(actual["source"])
    quality=BG.geometry(i,base,native,result,photo,~protected)
    if i in BG.pole.ROI and i!=58:
        t=BG.pole.tracks(image,BG.pole.ROI[i])
        quality["shaft"]=BG.pole.morphology(t)
    static=dict(raw=i,source_sha256=STATIC,changed=int(changed.sum()),vehicle_pixels=int(protected.sum()),
                protected_changed=0,a10_pixels=0,prediction_rgb=digest(pred.tobytes()),
                composite_rgb=digest(result.tobytes()),quality=quality,inference=call)
    require(static["prediction_rgb"]==call["rgb_sha256"],"Prediction RGB changed")
    if i==58:
        first,=[r for r in read(prev.OUT/"complete.json",FIRST)["rows"] if r["raw"]==58]
        require(first["condition"]==cond and first["native_composite_rgb_sha256"]==static["composite_rgb"]
                and np.array_equal(BG.pole.pixels(first["source"]),image)
                and static["inference"]==first["static"]["inference"],"First-screen raw058 output drift")
    return image,dict(raw=i,condition=cond,static=static,vehicle=None,identity_pose=False,
                      native_sha256=row["native_sha256"],native_composite_rgb_sha256=static["composite_rgb"],
                      reused=i==58)


def run(check_inputs=False,check_call=None):
    data=inputs()
    manifest=None if check_inputs else plan(data,check_call is None)
    items=[]
    for row in data["rows"]:
        i=row["raw"]
        if check_call is not None and i!=check_call:
            continue
        image,item=frame(row,manifest,data,check_inputs and i!=58)
        items.append((image,item))
    if check_inputs or check_call is not None:
        print(json.dumps(dict(verified=True,count=len(items),raws=[r["raw"] for _,r in items],
                             rgb=[digest(im.tobytes()) for im,_ in items])))
        return
    require([r["raw"] for _,r in items]==list(RAW),"Coverage")
    OUT.mkdir(exist_ok=True)
    rows=[]
    for image,item in items:
        path=OUT/("raw%03d.png"%item["raw"])
        if not path.exists():
            with path.open("xb") as stream:
                Image.fromarray(image).save(stream,"PNG")
        source_image=dict(path=str(path),sha256=sha(path),rgb_sha256=digest(image.tobytes()),width=832,height=480)
        require(path.resolve(strict=True)==path and np.array_equal(png(path,source_image["sha256"]),image)
                and source_image.keys()==item["condition"].keys()
                and item["condition"]==prev.quick.bindings(item["raw"])["actual"]["condition"],
                "Source or native condition moved")
        rows.append(dict(item,source=source_image))
    doc=dict(verified=True,case="right025",camera="front_left",checkpoint=MODEL,frames=17,
             method="qwen_target_to_native_35k",recam=False,seed=42,steps=40,predictions=17,new_calls=16,
             reused=[58],static_manifest=STATIC,replay_sha256=REPLAY,first_screen_sha256=FIRST,
             qwen_manifest_sha256=sha(PRED/"manifest.json"),session_sha256=sha(PRED/"session/end.json"),
             start_sha256=sha(PRED/"session/start.json"),
             code={Path(k).name:sha(k) for k in (__file__,source.__file__,prev.__file__,
                  BG.__file__,prev.quick.__file__,HERE/"quick_clip_qwen.py",HERE/"tri_qwen_kernel.py")},rows=rows)
    dest=OUT/"complete.json"
    if not dest.exists():
        with dest.open("x") as f:
            json.dump(doc,f,allow_nan=False,indent=1)
    require(read(dest)==doc,"Stale composite receipt")
    print(dest,sha(dest))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    m=p.add_mutually_exclusive_group()
    m.add_argument("--check-inputs",action="store_true")
    m.add_argument("--check-call",type=int,choices=RAW)
    run(**vars(p.parse_args()))
