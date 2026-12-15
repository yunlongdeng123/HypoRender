"""Prepare four Qwen sources only. The original ReCam conditions are immutable.

drivingeditor Python on CPU, from progressive. --check-pair reads the two
initial predictions without writing any frames. Default requires both runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import lateral_quick as quick
import lateral_qwen_compose as background
import lateral_qwen_vehicle as vehicle
from tri_observation import CANVAS, MODEL, NATIVE, digest, png, read, require, sha
from tri_audit import processed

HERE = Path(__file__).resolve().parent
TOP = HERE/"quick_qwen01"
OUT = TOP/"composite"
RAW = (39,58,77,145)
NATIVE_ROOT = HERE/"gpu_runs/right025_full01/native/right025/front_left"
MANIFEST = {
    "pair01":"5b152a9b770f08cd19fa6b294f9a819263e1346210bf9dfe9556594068bcc2b7",
    "rest01":"369fbc4839dc4fdf84056ced3ec51855c47f780cb984d8d3f8b280fa09282939"}


def prediction(raw,layer):
    car = layer=="a10"
    require((car and raw==145) or (layer=="static" and raw in RAW),"Unexpected layer")
    run = "pair01" if car or raw==58 else "rest01"
    folder = TOP/run
    prepared = read(folder/"prepared.json")
    end = read(folder/"session/end.json")
    require(prepared["driver"]==sha(HERE/"quick_qwen.py")
            and prepared["manifest_sha256"]==MANIFEST[run] and end["exit_code"]==0
            and end["dry_run_sha256"]==sha(folder/"checks/C_dry_run.json"),"Qwen session identity")
    plan = read(folder/"manifest.json",MANIFEST[run])
    job, = [j for j in plan["jobs"] if j["raw"]==raw and j["layer"]==layer]
    require(job["group"]=="C" and job["bypass"] is None and plan["history_disabled"] is True
            and plan["checkpoint_sha256"]==MODEL and not plan["compose_after_prediction"],
            "Expected fixed-reference Qwen C")
    inp = folder/job["primary"]
    ref = folder/plan["references"][layer]
    binding = job["new_source_binding"]
    proof = vehicle.PIN if car else background.PIN
    if car:
        record = read(TOP/"vehicle/manifest.json",proof)
        primary,reference = [record["files"][k]["sha256"] for k in ("input","reference")]
        require(record["reference_raw"]==146 and record["actor"]=="a10" and record["raw"]==raw,
                "Wrong foreground reference")
    else:
        record = read(TOP/"static/complete.json",proof)
        item, = [v for v in record["rows"] if v["raw"]==raw]
        primary,reference = item["sha256"],record["reference_sha256"]
        require(record["reference_raw"]==70 and item["receipt_sha256"]==
                sha(NATIVE_ROOT/f"raw{raw:03d}/receipt.json"),"Wrong static view")
    require(record["verified"] and record["checkpoint"]==MODEL and record["camera"]=="front_left"
            and binding==dict(camera="front_left",fixed_reference_sha256=reference,
                              input_sha256=primary,proof=proof)
            and sha(inp)==primary and sha(ref)==reference and record["prompt"]==job["prompt"],
            "Changed original input, prompt or appearance reference")
    out = folder/job["output"]
    require(out==folder/f"groups/C/{layer}/raw{raw:03d}.png" and out.resolve(strict=True)==out,
            "Unexpected prediction path")
    meta = out.with_suffix(".json")
    status = read(meta)
    call = status["effective_call"]
    require(status["status"]=="prediction_complete" and status["job"]==call["job"]==job
            and status["raw_prediction_before_postprocessing"] is True
            and call["prompt"]==record["prompt"] and not call["history_candidates"]
            and not call["history_fallback_to_C"]
            and call["ordered_images"]==[dict(role="current_geometry",path=inp.name),
                                         dict(role="fixed_appearance",path=ref.name)]
            and status["num_steps"]==len(status["timesteps"])==call["num_inference_steps"]
            ==plan["num_inference_steps"]==40 and call["seed"]==plan["seed"]==42
            and all(plan[k]==call[k] for k in ("sampling","model_recipe"))
            and np.isfinite(status["timesteps"]).all() and np.all(np.diff(status["timesteps"])<0)
            and status["seconds"]>0,"Changed 40-step sampling or conditioning")
    with Image.open(inp) as first,Image.open(ref) as second,Image.open(out) as image:
        require(call["actual_image_metadata"]==[dict(mode=x.mode,size=list(x.size)) for x in (first,second)]
                and image.mode=="RGBA" and image.size==first.size and image.format=="PNG","Prediction grid")
        alpha = list(image.getchannel("A").getextrema())
        # Qwen alpha is not a physical mask. Vehicle.compose keeps original
        # 35K alpha, actual frontmost ownership and its native support gate.
        rgb = np.array(image.convert("RGB"),dtype=np.uint8)
    return rgb,dict(run=run,raw=raw,layer=layer,receipt_sha256=sha(meta),manifest_sha256=MANIFEST[run],
                    primary_sha256=primary,reference_sha256=reference,prediction_sha256=sha(out),
                    rgb_sha256=digest(rgb.tobytes()),discarded_alpha=alpha,seconds=status["seconds"],
                    steps=40,seed=42)


def canvas(image):
    require(image.shape==(320,480,3) and image.dtype==np.uint8,"Wrong native RGB")
    official = quick.sample.prep.processed(Image.fromarray(image))
    independent = processed(image)
    require(official.size==CANVAS and official.mode=="RGB" and np.array_equal(official,independent)
            and quick.sample.window.rgb_sha(official)==digest(independent.tobytes()),"Preprocessing drift")
    return independent


def frame(raw, car_only=False):
    bound = quick.bindings(raw)
    actual = bound["actual"]
    cond = actual["condition"]
    folder = NATIVE_ROOT/f"raw{raw:03d}"
    receipt = read(folder/"receipt.json")
    native = png(folder/"native.png",receipt["files"]["native.png"],size=NATIVE)
    same = actual["same_pose"]
    require(receipt["raw"]==raw and receipt["camera"]==actual["target_T"] and same==(raw==145)
            and cond["rgb_sha256"]==digest(canvas(native).tobytes())
            and np.array_equal(png(cond["path"],cond["sha256"]),canvas(native)),"Wrong native condition")
    require((bound["reference"]["condition"]["rgb_sha256"]==cond["rgb_sha256"])==same and
            (not same or (actual["source_T"]==actual["target_T"] and
                          actual["source"]==bound["reference"]["source"])),"Identity control")
    static = car = None
    result = native
    if not car_only:
        rgb,record = prediction(raw,"static")
        result,static = background.compose(raw,rgb)
        require(static["protected_changed"]==0 and static["prediction_rgb"]==record["rgb_sha256"],
                "Foreground overwritten by static")
        static["inference"] = record
    if raw==145:
        rgb,record = prediction(raw,"a10")
        result,car = vehicle.compose(result,rgb)
        require(car["outside"]==0 and car["pred_rgb_sha256"]==record["rgb_sha256"],"Vehicle ownership")
        car["inference"] = record
    return canvas(result),dict(raw=raw,condition=cond,static=static,vehicle=car,identity_pose=same,
                               native_sha256=receipt["files"]["native.png"],
                               native_composite_rgb_sha256=digest(result.tobytes()))


def run(check_pair):
    if check_pair:
        for i in (58,145):
            _,m=frame(i,car_only=i==145)
            print(json.dumps(m,ensure_ascii=False,allow_nan=False))
        return
    items = [frame(i) for i in RAW]
    rows=[]
    OUT.mkdir(exist_ok=True)
    for image,item in items:
        file = OUT/("raw%03d.png"%item["raw"])
        if not file.exists():
            with file.open("xb") as stream:
                Image.fromarray(image).save(stream,"PNG")
        source=dict(path=str(file),sha256=sha(file),rgb_sha256=digest(image.tobytes()),width=832,height=480)
        require(file.resolve(strict=True)==file and np.array_equal(png(file,source["sha256"]),image)
                and source.keys()==item["condition"].keys() and
                item["condition"]==quick.bindings(item["raw"])["actual"]["condition"],
                "Source or condition changed")
        rows.append(dict(item,source=source))
    doc = dict(verified=True,case="right025",camera="front_left",checkpoint=MODEL,frames=4,
               method="qwen_target_to_native_35k",recam=False,seed=42,steps=40,predictions=5,
               static_manifest=background.PIN,vehicle_manifest=vehicle.PIN,
               code={Path(k).name:sha(k) for k in (__file__,quick.__file__,background.__file__,vehicle.__file__)},
               rows=rows)
    release = OUT/"complete.json"
    if not release.exists():
        with release.open("x",encoding="utf-8") as f:
            json.dump(doc,f,ensure_ascii=False,allow_nan=False,indent=1)
    require(read(release)==doc,"Stale release")
    print(release,sha(release))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-pair",action="store_true")
    run(parser.parse_args().check_pair)
