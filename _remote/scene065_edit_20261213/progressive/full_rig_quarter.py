"""R04 archive reuse for right025 plus the missing static visibility layers.

Run this file with drivingeditor Python -Bu, two-core affinity, no CUDA.
All 597 original GPU conditions and instance maps stay byte-identical.
Only 225 shifted exposures need layer data. Reuse the verified left probes.
"""
import argparse
import gc
import importlib.util
import os
import subprocess
import sys
import numpy as np
import full_rig as f
from full_rig import HERE,KEYS,MOVING,CAM,MODEL,NATIVE,Scene,lr,png,read,sha,save,require,digest

ROOT=HERE/"full_right025_01"
CASE="right025"
ORIGINAL=HERE/"gpu_runs/right025_full01"
ARCHIVE=[("quick_qwen01","b36c28263d1b46fde51a2f569c22617cb3c718c0eecd10344541dcdb139d5ac6"),
         ("quick_qwen_clip01","920ec89f54be96a11752e5e802b663eff046081d697e469597127b005c1e6e3a")]


def layer_cache():
    items={}
    for key,pin in ARCHIVE:
        base=HERE/key/"static"
        m=read(base/"complete.json",pin)
        require(m["case"]==CASE and m["camera"]=="front_left" and
                m["verified"] and m["checkpoint"]==MODEL,"Wrong probe release")
        for row in m["rows"]:
            i=row["raw"]
            if i not in MOVING:
                continue
            if i in items:
                require(row["layers_sha256"]==items[i][1]["layers_sha256"],"Layer replay mismatch")
            items[i]=(base,row)
    require(len(items)==19,"Unexpected probe archive")
    return items


def layer_from_cache(raw,folder,item):
    base,meta=item
    a=base/f"raw{raw:03d}_layers.npz"
    require(meta["receipt_sha256"]==sha(folder/"receipt.json")
            and sha(a)==meta["layers_sha256"],"Unbound original layers")
    with np.load(a,allow_pickle=False) as z:
        visible,alpha,linear=[z[k] for k in ("static_visible","static_alpha","rgb_linear")]
    rgb=png(base/f"raw{raw:03d}_native.png",sha(base/f"raw{raw:03d}_native.png"),size=NATIVE)
    require(digest(rgb.tobytes())==meta["raw_sha256"],"Wrong static bytes")
    return visible,alpha,linear,rgb,meta["static_weight_error"],"probe_cache"


def layer_from_cpu(worker,tap,i,registered):
    target=worker.query(i,CASE)
    require(np.max(abs(target["T_map_camera"]-registered["camera"]))<1e-8
            and target["exposure"]==registered["exposure"],"Layer camera")
    visible=tap[:,:,0].copy()
    linear=tap[:,:,1:].copy()
    # Match exactly the transform in Timed.render, including raw070.
    base=np.eye(4) if i==70 else worker.rt.data["camera"][i]@worker.rt.inverse
    solo=worker.backend.render(worker.delta@base,{},worker.backend.tags)
    residual=float(np.max(abs(tap[:,:,0]-solo["alpha"])))
    require(not solo["owner"].any() and residual<2.e-4 and
            np.max(abs(np.rint(linear.clip(0,1)*255)-target["rgb"]))<=1,"Render closure")
    return visible,solo["alpha"],linear,solo["rgb"],residual,"timed_cpu_35k"


def phase(stage):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and len(os.sched_getaffinity(0))<=2,"CPU only")
    route=lr.Route(HERE/"lane_render01/tri_lane_change.json")
    scene=Scene(CASE)
    data,actors=f.physical(route,scene)
    delta=np.array([r["ego_delta_map_m"] for r in scene.plan])
    t=(np.asarray(scene.timestamps)-scene.timestamps[0])*1e-6
    match=f.lat.pulse(t,data["ego"][:,2],.25)[0]
    require(abs(match-delta).max()<1.e-14 and set(np.flatnonzero(np.linalg.norm(delta,axis=1)))==MOVING,
            "Original pulse mismatch")
    summary=f.lat.audit(data,delta,False)[0]
    plan_rows=[]
    for i in range(199):
        D=lr.translation(delta[i])
        route.states[CASE,i]=(D@route.original[i],D,0.)
        plan_rows.append(dict(scene.plan[i],actors_sha256=actors[i]))
    plan_pin=save(ROOT/"plan.json",dict(case=CASE,scene=scene.scene,checkpoint=MODEL,frames=199,
        operation="R04",fps=10,summary=summary,rows=plan_rows))
    refs={}
    for cam in CAM:
        photo=scene.photos[70,cam]
        refs[cam]=f.link(f.Path(photo["image"]),ROOT/"reference"/(cam+".png"),photo["input_sha256"]["image"])
    top=read(ORIGINAL/"complete.json")
    require(top["case"]==CASE and top["verified"] and top["checkpoint"]==MODEL,"Original archive")
    pin=save(ROOT/"binding.json",dict(case=CASE,source_sha256=sha(ORIGINAL/"complete.json"),plan_sha256=plan_pin,
        references=refs,reference_raw=70,checkpoint=MODEL,source=str(ORIGINAL),code={f.Path(p).name:sha(p)
        for p in (__file__,f.__file__,lr.__file__,HERE/"lateral_qwen_static.py")}))
    clips=layer_cache()
    summary_cam={}
    receipts={}
    for k,cam in enumerate(CAM):
        base=ORIGINAL/"native"/CASE/cam
        records=read(base/"complete.json",top["receipts"][cam])["rows"]
        folder=ROOT/"native"/CASE/cam
        rows=[]
        worker=None
        try:
            for i in KEYS[stage]:
                r=records[i]
                source=base/f"raw{i:03d}"
                entry=folder/source.name
                calib=scene.calibration(i,cam,r)
                require(r==read(source/"receipt.json") and not r["gold_error"] and not r["shadow_effect"]
                        and (r["changed"]>0)==(i in MOVING),"Native receipt")
                if not (entry/"receipt.json").exists():
                    files={name:f.link(source/name,entry/name,h) for name,h in r["files"].items()}
                    native=png(entry/"native.png",files["native.png"],size=NATIVE)
                    require(digest(native.tobytes())==r["rgb"] and
                            (i in MOVING or r["base"]==r["rgb"]),"Original pixels")
                    kind,err,close=None,None,None
                    if i in MOVING:
                        if k==0 and i in clips:
                            evidence=layer_from_cache(i,source,clips[i])
                        else:
                            if worker is None:
                                worker=lr.TimedRig(route,k,ROOT)
                                spec=importlib.util.spec_from_file_location("quarter_tap",HERE/"lateral_qwen_static.py")
                                tap_module=importlib.util.module_from_spec(spec)
                                spec.loader.exec_module(tap_module)
                                tap_module.JOB=ROOT/"observer"
                                tap_module.JOB.mkdir(exist_ok=True)
                                tap=tap_module.instrument(worker.backend)
                            evidence=layer_from_cpu(worker,tap,i,r)
                        visible,a,linear,static,close,kind=evidence
                        e=abs(np.rint(linear.clip(0,1)*255)-native)
                        err=float(e.mean())
                        require(err<.12 and np.percentile(e,99.9)<=6 and
                                (visible-a).max()<2.e-4 and visible.min()>=0 and not ((a==0)&(visible>0)).any(),
                                "Stale CPU layer or invalid visibility")
                        weight=np.divide(visible,a,out=np.zeros_like(a),where=a>0)
                        files["static.png"]=f.image(entry/"static.png",static)
                        files["static_weight.npy"]=f.array(entry/"static_weight.npy",weight)
                        files["rgb_linear.npy"]=f.array(entry/"rgb_linear.npy",linear)
                    row=dict(r,files=files,world_actors_sha256=actors[i],static=i in MOVING,closure=close,
                        camera_timestamp_s=calib["exposure_timestamp_s"],timestamp_us=scene.timestamps[i],
                        layer_basis=kind,cpu_replay_mae=err,render_basis="verified_existing_35k_gpu",
                        original_receipt_sha256=sha(source/"receipt.json"))
                    save(entry/"receipt.json",row)
                row=read(entry/"receipt.json")
                require(row["original_receipt_sha256"]==sha(source/"receipt.json") and row["raw"]==i
                        and row["rgb"]==r["rgb"] and row["static"]==(i in MOVING)
                        and all(row["files"][n]==h for n,h in r["files"].items())
                        and all(sha(entry/n)==h for n,h in row["files"].items()),"Interrupted source binding")
                rows.append(row)
                if i%20==0:
                    print(stage,cam,i,flush=True)
        finally:
            if worker is not None:
                worker.rt.b=worker.backend
                if hasattr(worker.rt,"temp"):
                    worker.rt.temp.close()
                del worker,tap
                gc.collect()
        summary_cam[cam]=dict(moving=sum(r["static"] for r in rows),identical=sum(not r["changed"] for r in rows),
            max_mae=max((r["cpu_replay_mae"] or 0) for r in rows),max_weight_closure=max((r["closure"] or 0) for r in rows),
            reused_layers=sum(r["layer_basis"]=="probe_cache" for r in rows))
        receipts[cam]=save(folder/(stage+".json"),dict(verified=True,case=CASE,camera=cam,checkpoint=MODEL,
                          probe=stage!="complete",pins=pin,frames=len(rows),fps=10,training=0,rows=rows))
    out=dict(verified=True,case=CASE,checkpoint=MODEL,frames=len(KEYS[stage]),images=3*len(KEYS[stage]),
             cameras=list(CAM),receipts=receipts,binding=pin,training=0,probe=stage!="complete",stage=stage,
             geometry=summary,diagnostics=summary_cam,raws=KEYS[stage],native_only=True,recam=False,
             visual_verdict=None)
    print(stage,save(ROOT/(stage+".json"),out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=KEYS)
    args=p.parse_args()
    if args.stage:
        phase(args.stage)
    else:
        for s in KEYS:
            subprocess.run([sys.executable,"-Bu",__file__,"--stage",s],check=True)
