"""Fit no weights. Validate original camera before running the matched 4x5 screen."""
from pathlib import Path
import sys,time,subprocess,json
import numpy as np
from PIL import Image
import lateral_quick as q
from tri_run import HERE,sha,read,save,require
IDS=(39,58,77,145)
ROLES=("reference","actual","warp","native","qwen")
def encode(pipe,row,repeat):
    import torch
    from recamdriving.video import preprocess_frame
    require(sha(row["path"])==row["sha256"],"Input bytes")
    with Image.open(row["path"]) as im:
        require(im.size==(832,480) and im.mode=="RGB" and q.sample.window.rgb_sha(im)==row["rgb_sha256"],"Input pixels")
        x=preprocess_frame(im)
    video=torch.stack([x]*repeat,dim=1).unsqueeze(0).to(dtype=pipe.dtype)
    z=pipe.vae.encode(video,device=pipe.device,tiled=True,tile_size=(30,52),tile_stride=(15,26))
    require(torch.isfinite(z).all(),"VAE nonfinite")
    return z.to(device=pipe.device,dtype=pipe.dtype)

def quality(img,row):
    x=np.asarray(img,dtype=np.float32)
    y=np.asarray(Image.open(row["path"]),dtype=np.float32)
    mae=float(abs(x-y).mean())
    corr=float(np.corrcoef(x.ravel(),y.ravel())[0,1])
    return dict(mae=mae,pearson=corr if np.isfinite(corr) else None,passed=bool(mae<=16 and corr>=.8))

def inputs(i,source):
    row=q.bindings(i)
    c=row["actual"]["condition"]
    row["warp"]=dict(source=row["warp"]["source"],condition=c)
    row["native"]=dict(source=c,condition=c)
    row["qwen"]=dict(source=source,condition=c)
    return row

def score(root):
    env=q.q.env(q.q.S1)
    env["CUDA_VISIBLE_DEVICES"]=""
    with (root/"still_score.log").open("xb") as out:
        command="from pathlib import Path;from lateral_quick_score import evaluate;import sys,json;root=Path(sys.argv[1]);(root/'still_metrics.json').write_text(json.dumps(evaluate(root,'still',('native','qwen')),allow_nan=False))"
        subprocess.run([q.q.S1,"-B","-c",command,root],cwd=HERE,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    return read(root/"still_metrics.json")

def compare(pipe,root):
    import torch
    started=time.monotonic()
    trials=[]
    valid=None
    # Calibrate on the unedited image only. Do not optimise candidate scores.
    with torch.inference_mode():
        for repeat,center in ((5,True),(9,False),(9,True),(17,False),(17,True),(33,False)):
            n=(repeat+3)//4
            controls={}
            trial=dict(repeat=repeat,centered=center,measurements={})
            trials.append(trial)
            with q.shorten(pipe.model,n,center=center):
                for i in (58,145,39,77):
                    row=q.bindings(i)["reference"]
                    t=time.monotonic()
                    x,y=[encode(pipe,row[k],repeat) for k in ("source","condition")]
                    ims=q.infer(pipe,x,y,n)
                    img=ims[repeat//2]
                    result=quality(img,row["source"])
                    seconds=time.monotonic()-t
                    trial["measurements"][str(i)]=dict(result,seconds=seconds)
                    print("calibrate",repeat,center,i,result,flush=True)
                    save(root/"controls.json",trials)
                    if not result["passed"]:
                        img.save(root/f"invalid{len(trials)}.png")
                        break
                    controls[i]=(img,result,seconds)
            if len(controls)==4:
                valid=trial
                break
        if not valid:return False
        comp=HERE/"quick_qwen01/composite/complete.json"
        wait=time.monotonic()+120
        while not comp.exists() and time.monotonic()<wait:time.sleep(.5)
        data=read(comp)
        layers={r["raw"]:r["source"] for r in data["rows"]}
        require(sorted(layers)==list(IDS),"Expected four independent frames")
        records,paths=[],[]
        with q.shorten(pipe.model,n,center=center):
            for i in (58,145,39,77):
                rows=inputs(i,layers[i])
                cache={}
                for role in ROLES:
                    start=time.monotonic()
                    pair=rows[role]
                    ids=[pair[k]["rgb_sha256"] for k in ("source","condition")]
                    if role=="reference":
                        img,_,seconds=controls[i]
                    else:
                        for k in ("source","condition"):
                            r=pair[k]
                            if r["rgb_sha256"] not in cache:
                                cache[r["rgb_sha256"]]=encode(pipe,r,repeat)
                        img=q.infer(pipe,*[cache[h] for h in ids],n)[repeat//2]
                        seconds=time.monotonic()-start
                    f=root/"still"/role/f"raw{i:03d}.png"
                    f.parent.mkdir(exist_ok=True,parents=True)
                    img.save(f,compress_level=2)
                    digest=q.sample.window.rgb_sha(img)
                    require(digest not in ids,"Input copied")
                    paths.append(dict(raw=i,role=role,file=str(f.relative_to(root)),sha256=sha(f),bytes=f.stat().st_size,
                                      rgb_sha256=digest,input_rgb=ids))
                    records.append(dict(role=role,ids=[i],latent_length=n,seconds=seconds,finite_steps=q.STEPS,
                                        peak_reserved=torch.cuda.max_memory_reserved()))
                    print(i,role,seconds,flush=True)
    result=dict(group="still",frames=IDS,steps=q.STEPS,seed=q.SEED,camera="front_left",case="right025",
        direct_source_camera_offset_m=0,independent=True,elapsed_s=time.monotonic()-started,checkpoint=q.MODEL,
        short_temporal_grid=True,repeat=repeat,selected_index=repeat//2,control_valid=True,
        control_mae=[controls[i][1]["mae"] for i in IDS],temporal_positions=list(range(n))+list(range(31,31+n)),
        centered_frame_embeddings=center,training=0,full_run=False,driver=sha(q.__file__),composite=sha(comp),
        calibration=sha(__file__),scores=sha(HERE/"lateral_quick_score.py"),warp_condition="target_native",
        controls=trials)
    def by(order,sub):
        return sorted(sub,key=lambda r:(r["raw"] if "raw" in r else r["ids"][0],order.index(r["role"])))
    save(root/"all_images.json",dict(result,shots=by(ROLES,paths),calls=by(ROLES,records)))
    metrics=score(root)
    for name,roles in (("still",ROLES[:3]),("matched",ROLES)):
        save(root/(name+".json"),dict(result,metrics=metrics,shots=by(roles,[x for x in paths if x["role"] in roles]),
             calls=by(roles,[x for x in records if x["role"] in roles])))
    print(metrics["stats"],flush=True)
    return any(metrics["stats"][role]["candidate"] for role in ("qwen","warp"))
