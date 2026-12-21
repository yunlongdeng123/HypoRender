"""Scene 692. A single Qwen-Image-2.1-Turbo RGB input, native 960 x 640 RGBA generation."""
import math
import time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from qbind692 import (M, PROMPT, RES, SIZE, SIGMAS, VERSIONS, SEED,
                      require, digest, sha, rgb, read, save)


def vae_digest(native):
    x=np.asarray(native.convert('RGBA'),dtype=np.float32).transpose(2,0,1)
    return digest((x/255*2-1).tobytes())


def prepare(native):
    """Check the production resolution, real processor and native Turbo timesteps on CPU."""
    import torch, accelerate, transformers, diffusers
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import (
        calculate_dimensions, calculate_shift, retrieve_timesteps)
    from transformers import Qwen3VLProcessor
    require(not torch.cuda.is_initialized() and native.mode=='RGB' and native.size==SIZE,'Input')
    ver=[str(torch.__version__),diffusers.__version__,transformers.__version__,accelerate.__version__]
    require(ver==VERSIONS,'Runtime mismatch')
    require(calculate_dimensions(RES*RES,SIZE[0]/SIZE[1])[:2]==SIZE,'Incorrect image size')
    x=native.convert('RGBA')
    vae=VaeImageProcessor(vae_scale_factor=16,vae_latent_channels=64)
    pixels=vae.preprocess(x,width=SIZE[0],height=SIZE[1]).unsqueeze(2)
    require(pixels.shape==(1,4,1,640,960) and (pixels[:,3]==1.).all(),'VAE')
    require(digest(pixels.numpy().tobytes())==vae_digest(native),'VAE hash')
    proc=Qwen3VLProcessor.from_pretrained(M/'processor',local_files_only=True)
    template=('<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n'
              '<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>'+PROMPT+
              '<|im_end|>\n<|im_start|>assistant\n')
    vision=vae.resize(x,width=SIZE[0],height=SIZE[1])
    flat=Image.new('RGB',SIZE,(255,255,255))
    flat.paste(vision,mask=vision.getchannel('A'))
    t=proc(text=[template],images=[flat],padding=True,padding_side='left',return_tensors='pt')
    shape=t.image_grid_thw.tolist()
    require(torch.isfinite(t.pixel_values).all() and shape==[[1,40,60]],shape)
    s=FlowMatchEulerDiscreteScheduler.from_pretrained(M/'scheduler',local_files_only=True)
    ts,n=retrieve_timesteps(s,8,'cpu',sigmas=SIGMAS,mu=calculate_shift(60*40,256,8192,.5,.9))
    require(n==8 and torch.allclose(ts,torch.tensor(SIGMAS)*1000,atol=.001,rtol=0),'Timesteps')
    require(not torch.cuda.is_initialized(),'CPU only')
    return dict(versions=ver,vae_sha256=vae_digest(native),vision_sha256=digest(t.pixel_values.numpy().tobytes()),
                grid=shape,timesteps=ts.tolist(),pixel_shape=list(pixels.shape),model_calls=0)


def metrics(native,result):
    delta=np.asarray(result,dtype=np.int16)-np.asarray(native,dtype=np.int16)
    mse=float(np.square(delta,dtype=np.float64).mean())
    require(math.isfinite(mse) and mse>0,'Non-finite result or copied source')
    return dict(mae=float(np.abs(delta).mean()/255.),psnr=10*math.log10(255**2/mse))


def check_images(row,native):
    path=Path(row['path'])
    rgba=Path(row['rgba_path'])
    require(sha(path)==row['sha256'] and sha(rgba)==row['rgba_sha256'],'Digest mismatch')
    with Image.open(path) as img,Image.open(rgba) as full:
        require(img.mode=='RGB' and full.mode=='RGBA' and img.size==full.size==SIZE,'Format')
        require(digest(img.tobytes())==row['rgb_sha256'] and digest(full.tobytes())==row['rgba_pixel_sha256']
                and full.convert('RGB').tobytes()==img.tobytes(),'RGBA drift')
        require(row['alpha_nonopaque']==SIZE[0]*SIZE[1]-full.getchannel('A').histogram()[255],'Alpha')
        require(metrics(native,img)==row['metrics'],'Metrics drift')


def record(attempt,full,native):
    path,rgba=attempt/'rgb.png',attempt/'rgba.png'
    rgb_image=full.convert('RGB')
    for p,image in [(rgba,full),(path,rgb_image)]:
        with p.open('xb') as dest:
            image.save(dest,'PNG',compress_level=3)
    return dict(path=str(path),sha256=sha(path),rgb_sha256=digest(rgb_image.tobytes()),
                rgba_path=str(rgba),rgba_sha256=sha(rgba),rgba_pixel_sha256=digest(full.tobytes()),
                alpha_nonopaque=SIZE[0]*SIZE[1]-full.getchannel('A').histogram()[255],
                metrics=metrics(native,rgb_image))


def patch_trial(torch,call,x,w,b):
    def measure(a,z):
        start,stop=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        y=call(a,z,b).contiguous()
        stop.record()
        stop.synchronize()
        require(torch.isfinite(y).all(),'Vision projection')
        return y,start.elapsed_time(stop)/1000.
    # The canonical pass is always returned during smoke calibration.
    ref,original_s=measure(x,w)
    try:
        alt,trial_s=measure(x.contiguous(memory_format=torch.channels_last_3d),
                            w.contiguous(memory_format=torch.channels_last_3d))
        # Singleton output axes in channels_last_3d can have a final stride > 1.
        equal=ref.shape==alt.shape and torch.equal(ref.flatten().contiguous().view(torch.uint8),alt.flatten().contiguous().view(torch.uint8))
        detail=dict(trial_s=trial_s,equal=equal,use=equal and trial_s<.85*original_s,
                    reference=digest(ref.flatten().contiguous().view(torch.uint8).cpu().numpy().tobytes()),
                    candidate=digest(alt.flatten().contiguous().view(torch.uint8).cpu().numpy().tobytes()))
    except (RuntimeError,ValueError) as e:
        detail=dict(trial_s=None,equal=False,use=False,reason=str(e)[:230])
    return ref,dict(original_s=original_s,**detail)


class Engine:
    """Resident BF16 DiT and VAE, text encoder CPU offload. No inter-frame KV state."""
    def __init__(self,timesteps):
        import torch, accelerate, diffusers, transformers
        from diffusers import QwenImage21Pipeline
        require([str(torch.__version__),diffusers.__version__,transformers.__version__,
                 accelerate.__version__]==VERSIONS,'Runtime drift')
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16')
        self.torch=torch
        self.cuda=cuda=torch.device('cuda:0')
        self.timesteps=timesteps
        self.pipe=pipe=QwenImage21Pipeline.from_pretrained(M,torch_dtype=torch.bfloat16,local_files_only=True)
        accelerate.cpu_offload(pipe.text_encoder,cuda,offload_buffers=True)
        pipe.vae.to(cuda)
        pipe.transformer.to(cuda)
        pipe.set_progress_bar_config(disable=True)
        require(pipe._execution_device==cuda and list(pipe.config.sample_sigmas)==SIGMAS,'Schedule')
        torch.cuda.synchronize()

        def wrap(obj,attr,k):
            call=getattr(obj,attr)
            def visit(*args,**kw):
                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                value=call(*args,**kw)
                end.record()
                self.events.append((k,begin,end))
                if k=='decode':
                    require(torch.isfinite(value[0]).all(),'Nonfinite decode')
                return value
            setattr(obj,attr,visit)
        wrap(pipe.vae,'encode','encode')
        wrap(pipe.vae,'decode','decode')
        wrap(pipe.text_encoder,'forward','text')
        wrap(pipe.transformer,'forward','dit')
        process=pipe.image_processor.preprocess
        def checked(*a,**kw):
            result=process(*a,**kw)
            self.hashes.append(digest(result.cpu().numpy().tobytes()))
            return result
        pipe.image_processor.preprocess=checked
        conv=pipe.text_encoder.model.visual.patch_embed.proj
        original=conv._conv_forward
        def projection(x,w,b):
            self.patch_calls+=1
            if self.mode=='calibrate':
                start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                y,self.test=patch_trial(torch,original,x,w,b)
                end.record()
                end.synchronize()
                self.test['check_s']=start.elapsed_time(end)/1000.
                return y
            if self.mode=='layout':
                return original(x.contiguous(memory_format=torch.channels_last_3d),
                                w.contiguous(memory_format=torch.channels_last_3d),b).contiguous()
            return original(x,w,b)
        conv._conv_forward=projection

    def call(self,src,attempt,identity,mode,restore=None):
        torch=self.torch
        native=rgb(src)
        self.mode=mode
        self.test=None
        self.patch_calls=0
        g=torch.Generator(self.cuda).manual_seed(SEED)
        state=dict(identity=identity,source=src,seed=SEED,steps=8,vae=vae_digest(native),
                   generator=g.get_state().tolist())
        if restore is not None:
            require(sha(restore['input_path'])==restore['input_sha256'] and read(restore['input_path'])==state,
                    'Detached recovery state')
            g.set_state(torch.tensor(read(restore['input_path'])['generator'],dtype=torch.uint8))
            require(g.get_state().tolist()==state['generator'],'RNG state')
        save(attempt/'input.json',state)
        self.events=[]
        self.hashes=[]
        indices=[]
        def done(p,i,t,v):
            require(torch.isfinite(v['latents']).all(),'Nonfinite latent')
            indices.append(i)
            return v
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        with torch.inference_mode():
            out=self.pipe(prompt=PROMPT,image=native,width=960,height=640,output_resolution=RES,
                          num_inference_steps=8,true_cfg_scale=1.,negative_prompt=None,use_kv_cache=True,
                          generator=g,callback_on_step_end=done).images[0]
        torch.cuda.synchronize()
        wall=time.monotonic()-start
        require(Counter(k for k,_,_ in self.events)==dict(text=1,encode=1,dit=8,decode=1),'Forward count')
        require(indices==list(range(8)) and self.pipe.scheduler.timesteps.tolist()==self.timesteps,'Denoising')
        require(self.patch_calls==1 and self.hashes==[state['vae']] and out.mode=='RGBA' and out.size==SIZE,
                'Image pipeline mismatch')
        times={k:[] for k in ('text','encode','dit','decode')}
        for k,x,y in self.events:
            times[k].append(x.elapsed_time(y)/1000.)
        if self.test:
            times['text'][0]-=max(0.,self.test['check_s']-self.test['original_s'])
        require(all(math.isfinite(t) and t>0 for row in times.values() for t in row),'Timings')
        gpu_s=sum(map(sum,times.values()))
        result=dict(camera=src['camera'],raw=src['raw'],native_sha256=src['sha256'],identity=identity,
                    input_path=str(attempt/'input.json'),input_sha256=sha(attempt/'input.json'),
                    mode=mode,trial=self.test,cold_restore=restore is not None,steps=8,wall_s=wall,cuda_s=gpu_s,
                    times=times,peak_reserved=torch.cuda.max_memory_reserved(),**record(attempt,out,native))
        check_images(result,native)
        return result
