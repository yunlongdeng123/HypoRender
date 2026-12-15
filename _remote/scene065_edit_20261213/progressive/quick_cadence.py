"""Keep all 31 temporal positions. Only process local, single-exposure crops."""
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from PIL import Image
import time,dataclasses
import quick_calibration as cal
from quick_calibration import q,HERE,save,sha,require,read,quality

@contextmanager
def local(model,h,w):
    cfg=model.config
    try:
        require(cfg.latent_frames==31 and (cfg.token_height,cfg.token_width)==(30,52),"Config")
        model.config=dataclasses.replace(cfg,token_height=h,token_width=w)
        for b in model.blocks:
            b.token_height=h
            b.token_width=w
        yield
    finally:
        model.config=cfg
        for b in model.blocks:
            b.token_height=cfg.token_height
            b.token_width=cfg.token_width

def patch(pipe,items,coords,role,cache):
    import torch
    from recamdriving.video import preprocess_frame,tensor_to_frames
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from recamdriving.scheduler import FlowMatchScheduler
    x0,y0,w,h=coords
    def encode(key):
        rows=[item[role][key] for item in items]
        ids=tuple(row["rgb_sha256"] for row in rows)
        if ids in cache:return cache[ids]
        frames=[]
        for row in rows:
            require(sha(row["path"])==row["sha256"],"Input changed")
            img=Image.open(row["path"])
            require(q.sample.window.rgb_sha(img)==row["rgb_sha256"],"RGB drift")
            frames.append(preprocess_frame(img)[:,y0:y0+h,x0:x0+w].contiguous())
        if len(frames)==1:frames*=121
        else:
            require(len(frames)==17,"Expected 17 exposures")
            # First VAE step is a singleton. Every remaining group of 4
            # exposures corresponds to one raw. No future or invented RGB.
            spline=np.pad(np.arange(17),(7,7),mode="reflect")
            idx=np.r_[spline[:1],np.repeat(spline[1:],4)]
            require(len(idx)==121 and np.array_equal(idx[27:92:4],np.arange(17)),"Timing")
            frames=[frames[int(j)] for j in idx]
        video=torch.stack(frames,dim=1).unsqueeze(0).to(dtype=pipe.dtype)
        z=pipe.vae.encode(video,device=pipe.device,tiled=False).to(device=pipe.device,dtype=pipe.dtype)
        require(z.shape==(1,16,31,h//8,w//8) and torch.isfinite(z).all(),"VAE")
        cache[ids]=z
        return z
    s,c=encode("source"),encode("condition")
    sch=FlowMatchScheduler(num_inference_steps=12,shift=5.)
    x=torch.randn(s.shape,generator=torch.Generator("cpu").manual_seed(0),dtype=torch.float32).to(pipe.device,dtype=pipe.dtype)
    pose=torch.eye(4,dtype=pipe.dtype,device=pipe.device)[:3].reshape(1,1,12).repeat(1,62,1)
    with local(pipe.model,h//16,w//16),sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
        for t in sch.timesteps:
            velocity=pipe.model(torch.cat((x,s),dim=2),t.unsqueeze(0).to(pipe.device,dtype=pipe.dtype),pose,c)
            require(velocity.shape==x.shape and torch.isfinite(velocity).all(),"Bad velocity")
            x=sch.step(velocity,t,x)
    y=pipe.vae.decode(x,device=pipe.device,tiled=False)
    require(y.shape==(1,3,121,h,w),"Decode length")
    return tensor_to_frames(y[0,:,60:61] if len(items)==1 else y[0,:,27:92:4])

def run(pipe,root):
    import torch
    sources={r["raw"]:r["source"] for r in read(HERE/"quick_qwen01/composite/complete.json")["rows"]}
    meta=dict(checkpoint=q.MODEL,steps=12,seed=0,length=121,selected=60,repeat=121,code=sha(__file__),
              model_T=31,unique_frames_per_call=1,formal=False,rows=[])
    coords={58:(32,112,224,160),145:(160,240,288,160),39:(464,144,224,160),77:(432,96,224,160)}
    with torch.inference_mode():
        for i in (58,145,39,77):
            rows=cal.inputs(i,sources[i])
            cache={}
            x,y,w,h=coords[i]
            target=Image.open(rows["reference"]["source"]["path"]).crop((x,y,x+w,y+h))
            for role in cal.ROLES:
                start=time.monotonic()
                img,=patch(pipe,[rows],coords[i],role,cache)
                f=root/role/f"raw{i:03d}.png"
                f.parent.mkdir(exist_ok=True,parents=True)
                img.save(f)
                a=np.asarray(img,dtype=np.float32)
                b=np.asarray(target,dtype=np.float32)
                mae=float(np.mean(abs(a-b)))
                corr=float(np.corrcoef(a.ravel(),b.ravel())[0,1])
                metrics=dict(raw=i,role=role,box=coords[i],seconds=time.monotonic()-start,mae_photo=mae,
                    correlation=corr if np.isfinite(corr) else None,sha256=sha(f),bytes=f.stat().st_size,
                    inputs=[rows[role][k]["rgb_sha256"] for k in ("source","condition")])
                meta["rows"].append(metrics)
                save(root/"progress.json",meta)
                print("patch",i,role,mae,corr,metrics["seconds"],flush=True)
                if role=="reference" and not (mae<17 and corr>.78):
                    return False
    save(root/"complete.json",meta)
    return True
