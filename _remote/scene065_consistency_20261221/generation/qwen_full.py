"""Single-view RGB candidate for the original 35K trajectory. CPU preparation by default."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

W=Path('/root/autodl-tmp/_wsjob')
D=W/'scene065_consistency_20261221/generation'
OUT=D/'qwen_full'
MODEL=Path('/root/autodl-tmp/models/Qwen/Qwen-Image-2.1-Turbo')
RT=W/'S1_qwen_probe_20261201'
CODE=W/'S1_fixed_reference_108_complete_20261205/code'
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path[:0]=[str(CODE),str(RT/'compat'),str(RT/'runtime')]
PIP=RT/'runtime/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py'
CAMS=('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')
STAGES={'four':[45,78,118,145],'clip':list(range(39,52))}
SIGMAS=[1.,.978453,.95418,.926626,.89508,.845148,.704534,.414568]
PROMPT=('Restore the photographic clarity of this driving image. Reduce reconstruction blur, ghosting, '
        'speckle and broken textures. Keep the exact camera, perspective, crop, lighting, road layout, '
        'lane markings, signs, shadows and occlusions. Preserve every person and vehicle, including their '
        'identity, color, lights, silhouette, visibility, position and scale. Do not add, remove, move, '
        'duplicate or complete cropped objects. Return a fully opaque photograph.')
SIZE=(832,480)
def require(ok,detail):
    if not ok:
        raise ValueError(str(detail))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def sha(p):
    return digest(Path(p).read_bytes())

def read(p):
    return json.loads(Path(p).read_bytes())

def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        require(read(p)==x,p)
        return
    tmp=p.with_suffix('.partial.%d'%os.getpid())
    tmp.write_text(json.dumps(x,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)

def image(row):
    from PIL import Image
    path=Path(row['condition']['path'])
    require(path==W/'S1_front3_recam199_20261211/recam/prepared/keep'/row['camera']/'condition'/('raw%03d.png'%row['raw']),path)
    require(sha(path)==row['condition']['sha256']==row['source_condition_sha256'],path)
    with Image.open(path) as im:
        require(im.mode=='RGB' and im.size==SIZE and digest(im.tobytes())==row['condition']['rgb_sha256'],path)
        return im.copy()

def inputs():
    src=D/'qwen/inputs.json'
    require(sha(src)=='90f218948444d52044eede711fd6066da2f65cce6efdd3013418f0906a41fea9','Unexpected 35K index')
    rows=read(src)['rows']
    book={(r['camera'],r['raw']):r for r in rows}
    require(len(rows)==597 and set(book)=={(c,i) for c in CAMS for i in range(199)},'Camera alignment')
    require(sha(PIP)=='e75e4ce38d38e194edaac818bba99b2115b4bb2bfdbd15ce03a2813b0fe8856c','Pipeline code')
    require(sha(MODEL/'download_receipt_20261215.json')=='f0727fac460c2297e061a35f8d54c329f5d12f484fafb18c587e124d74fe4263','Turbo recipe')
    require(read(MODEL/'model_index.json')['sample_sigmas']==SIGMAS,'Schedule')
    return book

def prepare():
    from PIL import Image
    import torch, diffusers, transformers, accelerate
    from transformers import Qwen3VLProcessor
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions, retrieve_timesteps, calculate_shift
    from diffusers import QwenImage21Pipeline, FlowMatchEulerDiscreteScheduler
    from diffusers.image_processor import VaeImageProcessor
    require(not torch.cuda.is_available(),'CPU only')
    book=inputs()
    versions=[str(torch.__version__),diffusers.__version__,transformers.__version__,accelerate.__version__]
    require(versions==['2.9.1+cu128','0.43.0','5.17.0','1.13.0'],versions)
    require(calculate_dimensions(632**2,832/480)[:2]==SIZE,'Condition resized')
    proc=Qwen3VLProcessor.from_pretrained(MODEL/'processor',local_files_only=True)
    vae=VaeImageProcessor(vae_scale_factor=16,vae_latent_channels=64)
    s=FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL/'scheduler',local_files_only=True)
    ts,n=retrieve_timesteps(s,8,'cpu',sigmas=SIGMAS,mu=calculate_shift(52*30,256,8192,.5,.9))
    require(n==8 and torch.allclose(ts,torch.tensor(SIGMAS)*1000,atol=.001,rtol=0),'Scheduler drift')
    template=('<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n'
              '<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>'+PROMPT+
              '<|im_end|>\n<|im_start|>assistant\n')
    for stage,raws in STAGES.items():
        rows=[]
        for raw in raws:
            for camera in CAMS:
                r=book[camera,raw]
                im=image(r).convert('RGBA')
                x=vae.preprocess(im,width=832,height=480).unsqueeze(2)
                require(x.shape==(1,4,1,480,832) and torch.isfinite(x).all() and (x[:,3]==1).all(),'VAE preprocessing')
                vision=vae.resize(im,width=832,height=480)
                flat=Image.new('RGB',SIZE,(255,255,255))
                flat.paste(vision,mask=vision.getchannel('A'))
                t=proc(text=[template],images=[flat],padding=True,padding_side='left',return_tensors='pt')
                require(t.image_grid_thw.tolist()==[[1,30,52]] and torch.isfinite(t.pixel_values).all(),'Processor grid')
                rows.append(dict(**r,vae_sha256=digest(x.numpy().tobytes()),vision_sha256=digest(t.pixel_values.numpy().tobytes()),
                                 token_sha256=digest(t.input_ids.numpy().tobytes())))
        record=dict(status='CANDIDATE_INPUTS_ONLY',stage=stage,rows=rows,seed=42,steps=8,timesteps=ts.tolist(),
                    prompt=PROMPT,canvas_wh=list(SIZE),output_resolution=632,mask=False,photo=False,pe=False,
                    versions=versions,vae_shape=list(x.shape),vision_grid=t.image_grid_thw.tolist(),
                    code_sha256=sha(__file__),pipeline_sha256=sha(PIP),model_calls=0,training_updates=0)
        save(OUT/stage/'inputs.json',record)
        print(stage,len(rows),sha(OUT/stage/'inputs.json'),flush=True)

if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
    prepare()
