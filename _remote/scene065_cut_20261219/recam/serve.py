"""One-sided ReCamDriving diagnostic. No camera log, no video lookahead or in-place edits."""
import contextlib, dataclasses, hashlib, json, os, re, sys, time, traceback
from pathlib import Path
stdout=os.fdopen(os.dup(1),'w',buffering=1)
os.dup2(2,1)
import numpy as np
from PIL import Image
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from recamdriving.pipeline import ReCamDrivingPipeline
from recamdriving.video import tensor_to_frames
from recamdriving.scheduler import FlowMatchScheduler

HERE=Path(__file__).resolve().parent
J=HERE.parent
WEIGHTS=J.parent/'NovelView_video_priors_20261209'/'weights'
EXPECTED={'ReCamDriving.ckpt':'873c9836f729d242414ad0f2d9dbaa85eff2963cf0879a1c46d03c3d2216c1e6',
          'Wan2.1_VAE.pth':'38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981'}
W,H=480,320

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as fp:
        for b in iter(lambda: fp.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def check(value,message):
    if not value:raise ValueError(message)

def load():
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(7.35*2**30/torch.cuda.get_device_properties(0).total_memory)
    for name,digest in EXPECTED.items():
        check(sha(WEIGHTS/name)==digest,'Weight changed: '+name)
    model=ReCamDrivingPipeline.from_pretrained(WEIGHTS/'ReCamDriving.ckpt',vae_path=WEIGHTS/'Wan2.1_VAE.pth',device='cuda')
    torch.cuda.synchronize()
    print('Loaded in',time.monotonic()-start,'s',flush=True)
    return model

@contextlib.contextmanager
def grid(model,n):
    # As in lateral_quick.shorten, retain source/target temporal RoPE separation.
    cfg=model.config
    check(cfg.latent_frames==31 and (cfg.token_height,cfg.token_width)==(30,52),'Unexpected grid')
    phase=model.rotary_temporal
    tables=[b.frame_embedding for b in model.blocks]
    try:
        model.config=dataclasses.replace(cfg,latent_frames=n,token_height=H//16,token_width=W//16)
        model.rotary_temporal=torch.cat((phase[:n],phase[31:31+n]),0)
        for b,t in zip(model.blocks,tables):
            b.latent_frames=n
            b.token_height,b.token_width=H//16,W//16
            if n!=31:b.frame_embedding=torch.nn.Parameter(t[:n],requires_grad=False)
        yield
    finally:
        model.config=cfg
        model.rotary_temporal=phase
        for b,t in zip(model.blocks,tables):
            b.latent_frames=31
            b.token_height,b.token_width=cfg.token_height,cfg.token_width
            b.frame_embedding=t

def validate(row):
    out=Path(row['out'])
    check(out.is_absolute() and out.resolve()==out and J in out.parents and out.suffix=='.png','Expected new absolute PNG below job')
    frames=[Path(s) for s in row['frames']]
    raw=row['raw']
    check(type(raw)==int and 0<=raw<199 and len(frames) in (1,5,17),'Expected 1, 5 or 17 real images')
    indexes=[]
    for p in frames:
        check(p.is_absolute() and p.resolve()==p and J in p.parents and p.is_file() and p!=out,'Bad frame path')
        ids={int(i) for s in p.parts for i in re.findall(r'raw(\d{3})(?!\d)',s)}
        check(len(ids)==1,'Cannot bind input to a unique rawNNN')
        indexes.append(ids.pop())
    check(all(a<=b for a,b in zip(indexes,indexes[1:])) and indexes[-1]==raw,'Refuse future/out-of-order frames')
    check(not out.exists(),'Use a fresh output path')
    steps=row.get('steps',12)
    check(type(steps)==int and 1<=steps<=50,'steps')
    return out,frames,indexes,steps

@torch.inference_mode()
def run(pipe,row):
    start=time.monotonic()
    out,frames,idx,steps=validate(row)
    torch.cuda.reset_peak_memory_stats()
    method=row.get('grid','hold121')
    length=len(frames) if method=='short' else {'hold121':121,'hold61':61,'hold33':33,'hold17':17}[method]
    n=(length+3)//4
    pad=(length-len(frames))//2
    ims=[]
    for p in frames:
        with Image.open(p) as im:
            check(im.mode=='RGB' and im.size==(W,H),'Expected 480x320 RGB')
            ims.append(np.array(im))
    rgb=np.stack(ims)
    x0=torch.from_numpy(rgb).permute(3,0,1,2).float().div_(255).mul_(2).sub_(1).to(pipe.dtype)
    taps=np.clip(np.arange(length)-pad,0,len(frames)-1)
    video=x0[:,taps].unsqueeze(0).contiguous()
    z=pipe.vae.encode(video,device=pipe.device,tiled=False).to(pipe.device,dtype=pipe.dtype)
    check(tuple(z.shape)==(1,16,n,H//8,W//8) and torch.isfinite(z).all(),'VAE encode')
    enc=time.monotonic()
    scheduler=FlowMatchScheduler(num_inference_steps=steps,shift=5.)
    x=torch.randn(z.shape,generator=torch.Generator('cpu').manual_seed(0),dtype=torch.float32).to(pipe.device,dtype=pipe.dtype)
    pose=torch.eye(4,dtype=pipe.dtype,device=pipe.device)[:3].reshape(1,1,12).repeat(1,2*n,1)
    with grid(pipe.model,n),sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
        for t in scheduler.timesteps:
            velocity=pipe.model(torch.cat((x,z),dim=2),t.unsqueeze(0).to(pipe.device,dtype=pipe.dtype),pose,z)
            check(velocity.shape==x.shape and torch.isfinite(velocity).all(),'Nonfinite prediction')
            x=scheduler.step(velocity,t,x)
    torch.cuda.synchronize()
    denoised=time.monotonic()
    y=pipe.vae.decode(x,device=pipe.device,tiled=False)
    check(tuple(y.shape)==(1,3,length,H,W) and torch.isfinite(y).all(),'VAE decode')
    index=pad+len(frames)-1
    image,=tensor_to_frames(y[0,:,index:index+1])
    offline=[]
    if 'diagnostic' in row:
        directory=Path(row['diagnostic'])
        check(directory.is_absolute() and directory.resolve()==directory and HERE in directory.parents and len(set(idx))==len(idx),'Unsafe review path')
        directory.mkdir(exist_ok=False,parents=True)
        for t,im in zip(idx,tensor_to_frames(y[0,:,pad:index+1])):
            f=directory/('review%03d.png'%t)
            with f.open('xb') as fp:im.save(fp,format='PNG',compress_level=2)
            offline.append(dict(raw=t,sha256=sha(f),last_context=idx[-1],review_only=True))
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('xb') as fp:image.save(fp,format='PNG',compress_level=2)
    check(not offline or offline[-1]['sha256']==sha(out),'Endpoint differs from clip')
    f=np.asarray(image,dtype=float)
    g=np.asarray(ims[-1],dtype=float)
    corr=float(np.corrcoef(f.ravel(),g.ravel())[0,1])
    return dict(ok=True,raw=row['raw'],sha256=sha(out),grid=method,length=length,readout=index,
                source_condition='same',diffusion=True,inputs=idx,input_sha256=[sha(p) for p in frames],
                steps=steps,seed=0,offset=0,output=str(out),weights=EXPECTED,code=sha(Path(__file__)),review_only=offline,
                peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated(),
                mae=float(abs(f-g).mean()),correlation=corr if np.isfinite(corr) else None,
                seconds=time.monotonic()-start,vae_encode_s=enc-start,denoise_s=denoised-enc)

if __name__=='__main__':
    pipe=load()
    for line in sys.stdin:
        try: result=run(pipe,json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            result=dict(ok=False,error=str(exc))
        print(json.dumps(result,allow_nan=False),file=stdout,flush=True)
