"""Run CPU admission by default. A GPU and --generate are both required to denoise."""
import sys,argparse,os,time,inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import torch
import numpy as np
from adapter import SRC,teacher_inputs,source,composite,read
from stage import H,E,WAN,ART,CK,PIN,base,sha,save,room
from diffusers import AutoencoderKLWan,WanTransformer3DModel,UniPCMultistepScheduler
from model_training.pipeline.wan_pipeline import ArtifixerPipeline
from model_training.model_profiles import uses_expanded_timesteps
from model_eval.checkpoint_loading import eval_pipe_build_context, load_model_weights_from_pt
from model_eval.generation import generate,SamplingConfig
def build(device):
    pt=base(ART)/CK
    assert sha(pt)==PIN
    for r in read(H/'assets.json')[WAN]['files']:
        assert sha(base(WAN)/r['file'])==r['sha256']
    vae=AutoencoderKLWan.from_pretrained(str(base(WAN)/'vae'),local_files_only=True,torch_dtype=torch.bfloat16)
    scheduler=UniPCMultistepScheduler.from_pretrained(str(base(WAN)/'scheduler'),local_files_only=True)
    config=WanTransformer3DModel.load_config(str(base(WAN)/'transformer'),local_files_only=True)
    with eval_pipe_build_context(argparse.Namespace(checkpoint=pt)):
        pipe=ArtifixerPipeline(vae=vae,scheduler=scheduler,transformer=WanTransformer3DModel.from_config(config),
                tokenizer=None,text_encoder=None,default_negative_prompt_path=SRC/'default_negative_prompt.pt',
                frames_per_block=None,gradient_checkpointing=False,checkpoint_every_n_blocks=1,
                expand_timesteps=uses_expanded_timesteps(WAN))
    load_model_weights_from_pt(pipe.transformer,pt,device=device,dtype=torch.bfloat16)
    pipe=pipe.to(torch.bfloat16).to(device).eval().requires_grad_(False)
    assert all(not v.is_meta for v in [*pipe.parameters(),*pipe.buffers()])
    assert sum(p.numel() for p in pipe.transformer.parameters())==read(H/'teacher.json')['parameters']
    return pipe
def main(args):
    assert __debug__ and sys.flags.isolated and room()>18_000_000_000
    ck=read(H/'checks.json')
    assert all(sha(H/k)==v for k,v in ck['code'].items())
    assert sha(E/'inputs.json')==ck['sha256']
    if args.generate:
        assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
        assert read(H/'pipeline.json')['runner']==sha(Path(__file__))
        assert args.actor and args.base
        if args.refs:assert ck['cases'][args.actor+'/'+args.base]['refs']
        device=torch.device('cuda:0')
    else:
        assert not torch.cuda.is_available() and not Path('/dev/nvidia0').exists()
        device=torch.device('cpu')
    pipe=build(device)
    sampling=SamplingConfig(num_inference_steps=50,text_guidance_scale=5.,max_neighbors_per_encode=1)
    if not args.generate:
        matched=0
        for name,r in ck['cases'].items():
            for ref in ([False,True] if r['refs'] else [False]):
                feed=teacher_inputs(*name.split('/'),with_refs=ref)
                inspect.signature(pipe.forward_inference).bind(**feed,num_inference_steps=50,text_guidance_scale=5.,
                                max_neighbors_per_encode=1,show_progress=False,progress_bar_leave=False,noise_seed=42)
                matched+=1
        save(H/'pipeline.json',dict(runner=sha(Path(__file__)),preflight=sha(H/'checks.json'),
             pipeline=type(pipe).__name__,scheduler=type(pipe.scheduler).__name__,condition_bindings=matched,
             loaded='CPU BF16',denoising=False,frames=5,steps=50,guidance=5,seed=42))
        print('PASS',matched,room())
        return
    path=E/'results'/args.base/args.actor/('anchors' if args.refs else 'unpaired')
    assert not path.exists()
    inputs=teacher_inputs(args.actor,args.base,with_refs=args.refs,device=device)
    _,_,rgb,alpha,mask=source(args.actor,args.base)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    t=time.monotonic()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        video=generate(pipe,inputs,sampling,noise_seed=42)
    torch.cuda.synchronize()
    seconds=time.monotonic()-t
    assert tuple(video.shape)==(1,5,3,320,480) and torch.isfinite(video).all()
    pred=video[0].permute(0,2,3,1).float().cpu().clamp(0,1).mul(255).round().byte()
    out=composite(rgb,pred,mask)
    assert torch.equal(out[~mask],rgb[~mask])
    path.mkdir(parents=True)
    for key,tensor in [('candidate',pred),('composite',out)]:
        np.save(path/(key+'.npy'),tensor.numpy(),allow_pickle=False)
    save(path/'result.json',dict(peak=torch.cuda.max_memory_allocated(),seconds=seconds,seed=42,
         pipeline=sha(H/'pipeline.json'),inputs=ck['sha256'],actor=args.actor,base=args.base,refs=args.refs,
         changed=(out!=rgb).any(-1).sum().item(),protected_changes=0,
         files={p.name:sha(p) for p in path.glob('*.npy')}))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--generate',action='store_true')
    a.add_argument('--actor',choices=['a19','a3','a17','a9'])
    a.add_argument('--base',choices=['F25','V10'])
    a.add_argument('--refs',action='store_true')
    main(a.parse_args())
