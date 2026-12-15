"""Fast screen. Independent single-frame ReCam calls, then one gated 17-frame clip.

Uses the released weights and sampler schedule. The shorter temporal grid is
experimental. Slice matched target / source temporal positions, including the
original 31-token temporal RoPE separation between the two videos. Repeat a single exposure for video padding only.
Never mix distinct stills or use a temporal neighbour in the still test. No 121-frame job can be launched.
"""
import argparse
import contextlib
import dataclasses
import os
from pathlib import Path
import time
import signal
import subprocess
import sys
import json
import hashlib

from lateral_surface_queue import boundary
from tri_series import LOG
from tri_run import q,HERE,MODEL,LEASE,sha,read,save,require,runtime
import lateral_sample as sample

GROUPS={"still":(39,58,77,145),"clip":tuple(range(48,65))}
ROLES=("reference","actual","warp")
STEPS=12
SEED=0


def bindings(raw):
    start=0 if raw<99 else 78
    j=raw-start
    inputs=[]
    for route in ("lateral_actual01","lateral_warp02"):
        p=HERE/route/"right025/front_left"/str(start)/"pair.json"
        pair=read(p)
        require(pair["raw_start"]==start and pair["checkpoint_sha256"]==MODEL and
                pair["case"]=="right025" and pair["camera"]=="front_left","Unexpected pair")
        inputs.append(pair)
    a,w=inputs
    folder=sample.KEEP/"pairs/keep/CAM_FRONT_LEFT"
    manifest=folder/f"w{start:03d}_{start+120:03d}.json"
    require(sha(manifest)==a["keep_pair_sha256"],"Unedited input changed")
    original=read(manifest)
    actual=a["rows"][j]
    warp=w["rows"][j]
    ref=original["rows"][j]
    require(actual["raw"]==warp["raw"]==ref["raw"]==raw and
            ref["source"]==actual["source"] and a["edited_pair_sha256"]==w["edited_pair_sha256"]
            and w["warp_sha256"]==sha(HERE/"lateral_warp02/right025/front_left/complete.json")
            and actual["target_T"]==warp["target_T"] and
            (ref["source"]==warp["source"])==(raw==145),"Time or exposure drift")
    return dict(reference=ref,actual=actual,warp=warp)


def frames(group):
    return [[i] for i in GROUPS[group]] if group=="still" else [list(GROUPS[group])]


@contextlib.contextmanager
def shorten(model,n,center=False):
    import torch
    require(n in (1,2,3,5,9) and model.config.latent_frames==31,"Grid shape")
    full=model.config
    blocks=list(model.blocks)
    tables=[b.frame_embedding for b in blocks]
    phase=model.rotary_temporal
    try:
        model.config=dataclasses.replace(full,latent_frames=n)
        model.rotary_temporal=torch.cat((phase[:n],phase[31:31+n]),dim=0)
        for b,t in zip(blocks,tables):
            require(t.shape[0]==31,"Unexpected embedding table")
            b.latent_frames=n
            short=t[:n]
            if center:
                short=(short.float()-short.float().mean(0,keepdim=True)+t.float().mean(0,keepdim=True)).to(t.dtype)
            b.frame_embedding=torch.nn.Parameter(short,requires_grad=False)
        yield
    finally:
        model.config=full
        model.rotary_temporal=phase
        for b,t in zip(blocks,tables):
            b.latent_frames=31
            b.frame_embedding=t


def infer(pipe,source,condition,n):
    import torch
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from recamdriving.video import tensor_to_frames
    from recamdriving.scheduler import FlowMatchScheduler
    require(tuple(source.shape)==tuple(condition.shape)==(1,16,n,60,104),"Unexpected latent shapes")
    scheduler=FlowMatchScheduler(num_inference_steps=STEPS,shift=5.)
    gen=torch.Generator("cpu").manual_seed(SEED)
    x=torch.randn(source.shape,generator=gen,dtype=torch.float32).to(pipe.device,dtype=pipe.dtype)
    pose=torch.eye(4,dtype=pipe.dtype,device=pipe.device)[:3].reshape(1,1,12).repeat(1,n*2,1)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
        for t in scheduler.timesteps:
            output=pipe.model(torch.cat((x,source),dim=2),t.unsqueeze(0).to(pipe.device,dtype=pipe.dtype),pose,condition)
            require(output.shape==x.shape and torch.isfinite(output).all(),"Bad model output")
            x=scheduler.step(output,t,x)
    y=pipe.vae.decode(x,device=pipe.device,tiled=True,tile_size=(30,52),tile_stride=(15,26))
    require(tuple(y.shape)==(1,3,4*n-3,480,832),"Decode length")
    return tensor_to_frames(y[0])


def preview(pipe,root,group,repeat=1):
    import torch
    import numpy as np
    from PIL import Image
    from recamdriving.video import preprocess_frame
    n=(repeat+3)//4 if group=="still" else 5
    valid=[]
    start=time.monotonic()
    paths=[]
    records=[]
    with torch.inference_mode(),shorten(pipe.model,n):
        for index in frames(group):
            rows=[bindings(i) for i in index]
            cache={}
            def encode(role,key):
                batch=[item[role][key] for item in rows]
                key=tuple(x["rgb_sha256"] for x in batch)
                if key not in cache:
                    parts=[]
                    for a in batch:
                        require(sha(a["path"])==a["sha256"],"Input changed")
                        with Image.open(a["path"]) as im:
                            require(im.mode=="RGB" and im.size==(832,480) and
                                    sample.window.rgb_sha(im)==a["rgb_sha256"],"RGB changed")
                            parts.append(preprocess_frame(im))
                    video=torch.stack(parts*repeat,dim=1).unsqueeze(0).to(dtype=pipe.dtype)
                    z=pipe.vae.encode(video,device=pipe.device,tiled=True,tile_size=(30,52),tile_stride=(15,26))
                    require(torch.isfinite(z).all(),"VAE nonfinite")
                    cache[key]=z.to(device=pipe.device,dtype=pipe.dtype)
                return cache[key]
            for role in ROLES:
                t0=time.monotonic()
                s=encode(role,"source")
                c=encode(role,"condition")
                images=infer(pipe,s,c,n)
                require(len(images)==len(index)*repeat,"Output time axis")
                if group=="still":
                    images=[images[repeat//2]]
                if role=="reference":
                    for im,r in zip(images,rows):
                        with Image.open(r[role]["source"]["path"]) as real:
                            err=float(np.abs(np.asarray(im,dtype=np.float32)-np.asarray(real)).mean())
                            valid.append(err)
                            print("control mae",err,flush=True)
                            if err>16 or np.corrcoef(np.asarray(im).ravel(),np.asarray(Image.open(r[role]["source"]["path"])).ravel())[0,1]<.8:
                                im.save(root/"bad_control.png")
                                save(root/"invalid.json",dict(control_valid=False,mae=valid,repeat=repeat,raw=r[role]["raw"]))
                                return False
                for i,img,pair in zip(index,images,rows):
                    f=root/group/role/f"raw{i:03d}.png"
                    f.parent.mkdir(exist_ok=True,parents=True)
                    require(not f.exists(),"Preserve old output")
                    img.save(f,compress_level=2)
                    ids=[pair[role][k]["rgb_sha256"] for k in ("source","condition")]
                    digest=sample.window.rgb_sha(img)
                    require(digest not in ids,"Input copied")
                    paths.append(dict(raw=i,role=role,file=str(f.relative_to(root)),sha256=sha(f),
                        bytes=f.stat().st_size,rgb_sha256=digest,input_rgb=ids))
                records.append(dict(role=role,ids=index,latent_length=n,seconds=time.monotonic()-t0,
                    finite_steps=STEPS,peak_reserved=torch.cuda.max_memory_reserved()))
                print(group,role,index[0],round(records[-1]["seconds"],2),flush=True)
    res=dict(group=group,frames=GROUPS[group],shots=paths,calls=records,steps=STEPS,seed=SEED,
        camera="front_left",case="right025",direct_source_camera_offset_m=0,
        independent=group=="still",elapsed_s=time.monotonic()-start,checkpoint=MODEL,
        short_temporal_grid=True,repeat=repeat,selected_index=repeat//2,control_valid=True,control_mae=valid,temporal_positions=list(range(n))+list(range(31,31+n)),
        training=0,full_run=False,driver=sha(__file__),scores=sha(HERE/"lateral_quick_score.py"))
    save(root/(group+"_images.json"),res)
    env=q.env(q.S1)
    env["CUDA_VISIBLE_DEVICES"]=""
    with (root/(group+"_score.log")).open("xb") as out:
        command="from pathlib import Path;from lateral_quick_score import evaluate;import sys,json;root=Path(sys.argv[1]);group=sys.argv[2];(root/(group+'_metrics.json')).write_text(json.dumps(evaluate(root,group),allow_nan=False))"
        subprocess.run([q.S1,"-B","-c",command,root,group],cwd=HERE,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    verdict=read(root/(group+"_metrics.json"))
    res["metrics"]=verdict
    save(root/(group+".json"),res)
    print("screen",group,res["elapsed_s"],verdict["advance"],verdict["reasons"],flush=True)
    return verdict["advance"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=["after_left","run","check","compare","patch"])
    p.add_argument("key")
    p.add_argument("--repeat",type=int,choices=(1,5,9,17,33),default=5)
    p.add_argument("--clip",action="store_true")
    args=p.parse_args()
    require(args.key.isidentifier(),"Invalid path")
    for i in GROUPS["still"]:bindings(i)
    if args.job=="check":
        print("Four input bindings verified")
        return
    logs=LOG/args.key
    logs.mkdir(exist_ok=False)
    root=HERE/args.key
    root.mkdir(exist_ok=False)
    def stop(*_):
        raise RuntimeError("Stopped")
    signal.signal(signal.SIGTERM,stop)
    def state(phase,**kw):
        d=dict(stage=phase,pid=os.getpid(),time=time.strftime("%F %T"),keep_on=True,**kw)
        print(d,flush=True)
        save(logs/"status.json",d)
    state("waiting")
    try:
        with boundary(logs) if args.job=="after_left" else contextlib.nullcontext(),LEASE.open("rb") as lease:
            q.lock(lease)
            device=runtime()
            state("loading",device=device)
            import torch
            torch.set_num_threads(3)
            from recamdriving.pipeline import ReCamDrivingPipeline
            sample.vendor_check()
            deps=sample.c.dependency_identity()
            require(deps["vendor_commit"]==sample.VENDOR_SHA and deps["vae_sha256"]==sample.VAE_SHA,"Model drift")
            pipe=ReCamDrivingPipeline.from_pretrained(deps["model"],vae_path=deps["vae"],device="cuda")
            if args.job=="patch":
                import quick_patch
                ok=quick_patch.run(pipe,root)
                state("screened" if ok else "rejected",formal=False)
                return
            if args.job=="compare":
                import quick_calibration as calib
                state("controls")
                result=calib.compare(pipe,root)
                state("screened" if result else "rejected",formal=False)
                return
            state("still")
            ok=preview(pipe,root,"still",args.repeat)
            if not ok:
                state("rejected",group="still")
                return
            if not args.clip:
                state("screened",group="still",formal=False)
                return
            state("clip")
            ok=preview(pipe,root,"clip")
            state("screened" if ok else "rejected",group="clip",formal=False)
    except Exception as e:
        state("failed",error=str(e)[-370:])
        raise


if __name__=="__main__":main()
