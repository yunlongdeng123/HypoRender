"""One unchanged Qwen 2.1 Turbo image call. Imported by the guarded controller."""
from pathlib import Path
import math
import time

import numpy as np
from PIL import Image

from qwen_full import PROMPT, SIZE, SIGMAS, digest, image, read, require, save, sha


def vae_sha(im):
    pixels=np.asarray(im.convert('RGBA'),dtype=np.float32).transpose(2,0,1)
    return digest((pixels/255*2-1).tobytes())


def evaluate(native, result):
    diff=np.asarray(result,dtype=np.int16)-np.asarray(native,dtype=np.int16)
    mae=float(np.abs(diff).mean())
    mse=float(np.square(diff,dtype=np.float64).mean())
    require(mse>0 and math.isfinite(mse),'Copied 35K input')
    return {'mae':mae,'psnr_db':10*math.log10(255**2/mse)}


def rgba_record(path,canvas):
    rgba=path.with_suffix('.rgba.png')
    rgb=canvas.convert('RGB')
    alpha=canvas.getchannel('A')
    path.parent.mkdir(parents=True,exist_ok=True)
    with rgba.open('xb') as f:
        canvas.save(f,'PNG')
    with path.open('xb') as f:
        rgb.save(f,'PNG')
    return dict(frame_path=str(path),frame_sha256=sha(path),frame_rgb_sha256=digest(rgb.tobytes()),
                rgba=str(rgba),rgba_sha256=sha(rgba),rgba_pixel_sha256=digest(canvas.tobytes()),
                alpha_minmax=list(alpha.getextrema()),alpha_nonopaque=SIZE[0]*SIZE[1]-alpha.histogram()[255])


def verify_image(record,native):
    rgb_path=Path(record['frame_path'])
    rgba_path=Path(record['rgba'])
    require(sha(rgb_path)==record['frame_sha256'] and sha(rgba_path)==record['rgba_sha256'],'File digest')
    with Image.open(rgb_path) as rgb,Image.open(rgba_path) as rgba:
        require(rgb.size==rgba.size==SIZE and rgb.mode=='RGB' and rgba.mode=='RGBA','Canvas')
        require(digest(rgb.tobytes())==record['frame_rgb_sha256'] and
                digest(rgba.tobytes())==record['rgba_pixel_sha256'] and
                rgba.convert('RGB').tobytes()==rgb.tobytes(),'RGB/RGBA mismatch')
        alpha=rgba.getchannel('A')
        require(record['alpha_minmax']==list(alpha.getextrema()) and
                record['alpha_nonopaque']==SIZE[0]*SIZE[1]-alpha.histogram()[255],'Alpha statistics')
        require(record['vs_input_35k']==evaluate(native,rgb),'Evaluation mismatch')


class Inference:
    def __init__(self,model,versions,timesteps):
        import torch, accelerate, diffusers, transformers
        from diffusers import QwenImage21Pipeline
        from motion_proj.worldsim_v9.reference_inference import denoise_residency
        require([str(torch.__version__),diffusers.__version__,transformers.__version__,accelerate.__version__]==versions,'Runtime drift')
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 required')
        self.torch=torch
        self.cuda=cuda=torch.device('cuda:0')
        self.place=denoise_residency
        self.timesteps=timesteps
        self.pipe=pipe=QwenImage21Pipeline.from_pretrained(model,torch_dtype=torch.bfloat16,local_files_only=True)
        accelerate.cpu_offload(pipe.text_encoder,cuda,offload_buffers=True)
        pipe.vae.to(cuda)
        pipe.set_progress_bar_config(disable=True)
        require(pipe._execution_device==cuda and list(pipe.config.sample_sigmas)==SIGMAS,'Device or sampling')
        # Instrument only actual module calls. Transfers inside offloaded modules count;
        # model loading, host preprocessing, file I/O and stage switches are excluded.
        def wrap(obj,attr,key):
            function=getattr(obj,attr)
            def observe(*a,**kw):
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                start.record()
                value=function(*a,**kw)
                end.record()
                self.events.append((key,start,end))
                if key=='decode':
                    require(torch.isfinite(value[0]).all(),'Nonfinite VAE output')
                return value
            setattr(obj,attr,observe)
        wrap(pipe.vae,'encode','encode')
        wrap(pipe.vae,'decode','decode')
        wrap(pipe.text_encoder,'forward','text')
        wrap(pipe.transformer,'forward','dit')
        preprocess=pipe.image_processor.preprocess
        def seen(*a,**kw):
            value=preprocess(*a,**kw)
            self.hashes.append(digest(value.cpu().numpy().tobytes()))
            return value
        pipe.image_processor.preprocess=seen

    def call(self,row,attempt,identity,restore=None):
        torch=self.torch
        pipe=self.pipe
        native=image(row)
        state_path=attempt/'input.json'
        g=torch.Generator(self.cuda).manual_seed(42)
        initial=g.get_state()
        state=dict(identity=identity,input=row,seed=42,initial_generator_bytes=initial.tolist(),
                   vae_sha256=vae_sha(native),history=False,steps=8)
        if restore:
            saved=read(restore['input_state'])
            require(sha(restore['input_state'])==restore['state_sha256'] and saved==state,'Checkpoint drift')
            g.set_state(torch.tensor(saved['initial_generator_bytes'],dtype=torch.uint8))
            require(torch.equal(initial,g.get_state()),'RNG restoration')
            native=image(saved['input'])
        save(state_path,state)
        self.events=[]
        self.hashes=[]
        indices=[]
        done=self.place(pipe,self.cuda,torch)['callback_on_step_end']
        def after(module,i,t,values):
            require(torch.isfinite(values['latents']).all(),'Nonfinite latent')
            indices.append(i)
            return done(module,i,t,values)
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        with torch.inference_mode():
            out=pipe(prompt=PROMPT,image=native,width=832,height=480,output_resolution=632,
                     num_inference_steps=8,true_cfg_scale=1.,use_kv_cache=True,negative_prompt=None,
                     generator=g,callback_on_step_end=after).images[0]
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        require([k for k,_,_ in self.events]==['text','encode']+['dit']*8+['decode'],'Unexpected forward count')
        require(indices==list(range(8)) and pipe.scheduler.timesteps.tolist()==self.timesteps,'Scheduler drift')
        require(self.hashes==[state['vae_sha256']] and out.mode=='RGBA' and out.size==SIZE,'VAE or output mismatch')
        timings={k:[] for k in ('text','encode','dit','decode')}
        for key,a,b in self.events:
            timings[key].append(a.elapsed_time(b)/1000.)
        result=dict(raw=row['raw'],camera=row['camera'],source_condition_sha256=row['source_condition_sha256'],
                    identity=identity,steps=8,vs_input_35k=evaluate(native,out.convert('RGB')),
                    input_state=str(state_path),state_sha256=sha(state_path),cold_restore=bool(restore),
                    cuda_seconds_by_module=timings,cuda_s=sum(map(sum,timings.values())),wall_s=elapsed,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    **rgba_record(attempt/'frame.png',out))
        verify_image(result,native)
        if restore:
            for key in ('source_condition_sha256','frame_rgb_sha256','rgba_pixel_sha256','vs_input_35k','state_sha256'):
                require(result[key]==restore[key],f'Cold replay mismatch: {key}')
        return result
