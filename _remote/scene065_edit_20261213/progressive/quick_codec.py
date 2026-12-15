"""Measure only the official VAE round trip on the 17 unedited exposures."""
from quick_calibration import q,HERE,save,sha,read,require
import numpy as np
from PIL import Image
import os,subprocess,json
def indexes(mode):
    x=np.arange(17)
    if mode in ("edge","reflect"):
        return np.pad(x,(52,52),mode=mode),np.arange(52,69)
    if mode=="four":
        t=np.pad(x,(7,7),mode="reflect")
        return np.r_[t[:1],np.repeat(t[1:],4)],np.arange(27,92,4)
    require(mode=="seven","Cadence")
    return np.pad(np.repeat(x,7),(1,1),mode="edge"),np.arange(4,117,7)
def run():
    import torch
    from recamdriving.pipeline import ReCamDrivingPipeline
    from recamdriving.video import preprocess_frame,tensor_to_frames
    inputs=[q.bindings(i)["reference"]["source"] for i in range(48,65)]
    imgs=[]
    for row in inputs:
        require(sha(row["path"])==row["sha256"],"Source binding")
        imgs.append(preprocess_frame(Image.open(row["path"]))[:,112:272,:512].contiguous())
    root=HERE/"quick_codec01"
    root.mkdir(exist_ok=False)
    results={}
    with q.LEASE.open("rb") as lease,torch.inference_mode():
        q.q.lock(lease)
        device=q.runtime()
        q.sample.vendor_check()
        deps=q.sample.c.dependency_identity()
        require(deps["vae_sha256"]==q.sample.VAE_SHA,"VAE binding")
        pipe=ReCamDrivingPipeline.from_pretrained(deps["model"],vae_path=deps["vae"],device="cuda")
        for mode in ("edge","reflect","four","seven"):
            idx,slice_=indexes(mode)
            require(np.array_equal(idx[slice_],np.arange(17)) and len(idx)==121,"Decode grid")
            video=torch.stack([imgs[j] for j in idx],dim=1).unsqueeze(0).to(dtype=pipe.dtype)
            z=pipe.vae.encode(video,device=pipe.device,tiled=False).to(device=pipe.device,dtype=pipe.dtype)
            rgb=pipe.vae.decode(z,device=pipe.device,tiled=False)[0,:,slice_.tolist()]
            require(torch.isfinite(rgb).all() and rgb.shape==(3,17,160,512),"Reconstruction")
            folder=root/mode
            folder.mkdir()
            for i,img in enumerate(tensor_to_frames(rgb),48):img.save(folder/f"raw{i:03d}.png")
            env=q.q.env(q.q.S1)
            env["CUDA_VISIBLE_DEVICES"]=""
            test="""import quick_seq_score as s,sys,json
from pathlib import Path
import numpy as np
from PIL import Image
out=[]
for i,x in s.shaft.ROI.items():
 im=np.asarray(Image.open(Path(sys.argv[1])/f'raw{i:03d}.png'))
 photo=s.ev.rgb(s.q.bindings(i)['reference']['source'])[s.CROP]
 pos=s.shape(s.detect(np.pad(im,((112,0),(0,0),(0,0))),x))
 ref=s.shape(s.detect(np.pad(photo,((112,0),(0,0),(0,0))),x))
 out.append(dict(raw=i,mae=s.ev.mae(im,photo),corr=s.rnd(np.corrcoef(im.ravel(),photo.ravel())[0,1]),reliable=pos['reliable'],centre=pos['x_px'],target=ref['x_px']))
print(json.dumps(out))"""
            records=json.loads(subprocess.check_output([q.q.S1,"-B","-c",test,folder],env=env,cwd=HERE).splitlines()[-1])
            results[mode]=records
            print("codec",mode,sum(x["reliable"] for x in records),records[4],flush=True)
            save(root/"codec.json",dict(results=results,hardware=device,vae=deps["vae_sha256"],code=sha(__file__),dit_calls=0))
