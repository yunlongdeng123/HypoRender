"""Frozen, local-only VACE adapter. Default path is CPU-only and never denoises."""
from pathlib import Path
import sys,os,hashlib,json,io,shutil,time,argparse
H=Path(__file__).resolve().parent
D=Path('/root/autodl-tmp/_wsjob/s2_zero_20270102')
I=D/'inputs'
sys.path[:0]=[str(H),str(D/'py')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
import weights
from weights import OUT
import torch,numpy as np
from PIL import Image
from accelerate import init_empty_weights
from transformers import UMT5Config,UMT5EncoderModel,T5TokenizerFast
from diffusers import WanVACEPipeline,WanVACETransformer3DModel,AutoencoderKLWan,UniPCMultistepScheduler
from safetensors import safe_open
import diffusers,transformers,accelerate,inspect
PIN='496695aac4afbb4b97ecb1f579de014d0c055c16ac87097e832edeb78af38615'
ALT='512483ed99445deeb4757f7189b8fd9e9e521982eb7fc62b4b05b12b02b5ee67'
W,Y=832,480
PROMPT=('A realistic daytime driving camera at a suburban intersection. Continuous asphalt, lane markings, '
        'curbs and roadside details matching the visible surroundings and camera motion. Natural daylight.')
NEG='new vehicles, new people, ghost cars, duplicated objects, warped road markings, flicker, blur, watermarks'
SETTINGS=dict(prompt=PROMPT,negative_prompt=NEG,num_inference_steps=30,guidance_scale=5.0,conditioning_scale=1.0,width=W,height=Y)
SEED=20270102
GROUPS={'singles':['s1','s2','s3','s4'],'motion':['left','right'],'clip':['v1'],'visibility':['alt3','alt17']}
def digest(b):return hashlib.sha256(b).hexdigest()
def save(p,v):
    raw=(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==raw,p
    else:
        with p.open('xb') as f:f.write(raw)
    return digest(raw)
def image(f,k,root):
    path=root/f[k];assert path.resolve()==path and path.is_relative_to(root)
    b=path.read_bytes();assert digest(b)==f[k+'_sha256']
    a=np.asarray(Image.open(io.BytesIO(b)))
    assert a.dtype==np.uint8
    return a
def pack(case):
    root=D/'controls' if case['id'] in GROUPS['visibility'] else I
    rgb=np.stack([image(f,'rgb',root) for f in case['frames']])
    m=np.stack([image(f,'mask',root) for f in case['frames']])
    assert np.all((m==0)|(m==255)) and rgb.shape==(*m.shape,3)
    m=m==255
    n=len(m);assert n in (1,5) and m.shape[1:]==(640,960)
    # Keep the crop fixed in camera coordinates. No resizing and no border interpolation.
    y,x=np.nonzero(m.any(axis=0))
    x0=int(np.clip((x.min()+x.max()+1-W)//2,0,960-W))
    y0=int(np.clip((y.min()+y.max()+1-Y)//2,0,640-Y))
    region=np.s_[:,y0:y0+Y,x0:x0+W]
    mask=m[region].copy();assert mask.sum()==m.sum() and mask.any(axis=(1,2)).all()
    keep=rgb[region].astype('f')/255.
    hole=keep.copy();hole[mask]=.5
    return dict(raw=rgb,mask=m,area=region,roi=[x0,y0,W,Y],keep=keep,hole=hole,
                matte=np.repeat(mask[...,None],3,axis=-1).astype('f'))
def composite(p,pred):
    assert pred.shape==p['keep'].shape and np.isfinite(pred).all()
    rgb=p['raw'].copy();crop=rgb[p['area']];m=p['matte'][:,:,:,0]>0
    proposal=np.rint(pred.clip(0.,1.)*255.).astype('u1')
    crop[m]=proposal[m]
    assert np.array_equal(rgb[~p['mask']],p['raw'][~p['mask']])
    return rgb
def options(p,mode):
    return dict(**SETTINGS,video=p[mode][None],mask=p['matte'][None],num_frames=len(p['mask']))
def structure():
    cfg=json.loads((OUT/'model_index.json').read_bytes())
    assert cfg['_class_name']=='WanVACEPipeline'
    tok=T5TokenizerFast.from_pretrained(OUT/'tokenizer',local_files_only=True)
    scheduler=UniPCMultistepScheduler.from_pretrained(OUT/'scheduler',local_files_only=True)
    with init_empty_weights():
        txt=UMT5EncoderModel(UMT5Config.from_pretrained(OUT/'text_encoder',local_files_only=True))
        vae=AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(OUT/'vae'))
        dit=WanVACETransformer3DModel.from_config(WanVACETransformer3DModel.load_config(OUT/'transformer'))
    assert dit.config.vace_in_channels==96 and dit.config.in_channels==16
    pipe=WanVACEPipeline(tokenizer=tok,text_encoder=txt,vae=vae,transformer=dit,scheduler=scheduler)
    return pipe
def inventory(pipe):
    receipt=json.loads((H/'wan.json').read_bytes())
    assert receipt['revision']==weights.REV
    facts={}
    for key in ['transformer','text_encoder','vae']:
        module=getattr(pipe,key)
        layout={k:list(t.shape) for k,t in module.state_dict().items()}
        actual={};who={};types={}
        for name in sorted((OUT/key).glob('*.safetensors')):
            with safe_open(name,framework='pt',device='cpu') as f:
                for k in f.keys():
                    s=f.get_slice(k);assert k not in actual
                    actual[k]=s.get_shape();who[k]=name.name
                    dtype=s.get_dtype()
                    types[dtype]=types.get(dtype,0)+int(np.prod(actual[k]))
        for path in (OUT/key).glob('*.index.json'):
            assert json.loads(path.read_bytes())['weight_map']==who
        tied=[]
        if key=='text_encoder' and 'encoder.embed_tokens.weight' not in actual and 'shared.weight' in actual:
            assert layout['encoder.embed_tokens.weight']==layout['shared.weight']
            tied.append('encoder.embed_tokens.weight')
            layout.pop(tied[0])
        assert actual==layout,(key,list(set(actual)-set(layout))[:6],list(set(layout)-set(actual))[:6],
                [(k,v,actual[k]) for k,v in layout.items() if k in actual and actual[k]!=v][:3])
        facts[key]=dict(keys=len(actual),dtypes=types,tied=tied)
    return facts
def dry(cases,complete):
    assert not torch.cuda.is_available() and not Path('/dev/nvidia0').exists()
    pipe=structure()
    result={}
    for name,c in cases.items():
        p=pack(c);mask=p['matte'][:,:,:,0]>0
        assert np.array_equal(composite(p,p['keep']),p['raw'])
        flip=composite(p,1.-p['keep'])
        assert np.array_equal(flip[p['mask']],255-p['raw'][p['mask']])
        previous=None
        for mode in ('keep','hole'):
            kw=options(p,mode)
            pipe.check_inputs(PROMPT,NEG,Y,W,video=kw['video'],mask=kw['mask'],callback_on_step_end_tensor_inputs=['latents'])
            num=kw['num_frames']
            v,m,r=pipe.preprocess_conditions(kw['video'],kw['mask'],None,1,Y,W,num,torch.float32,'cpu')
            assert v.shape==m.shape==(1,3,num,Y,W) and r==[[]]
            expected=torch.from_numpy(p['matte']).permute(3,0,1,2).unsqueeze(0)
            assert torch.equal(expected,m)
            fixed=v*(1-m)
            if previous is None:previous=fixed
            else:assert torch.equal(fixed,previous) and not (v*m).count_nonzero().item()
            latent=pipe.prepare_masks(m,r,None)
            assert latent.shape==(1,64,(num+3)//4,Y//8,W//8) and latent.count_nonzero()>0
        result[name]=dict(rect=p['roi'],frames=num,mask_pixels=int(mask.sum()),latent_mask=list(latent.shape),
                       protected_changes=0,normalized_hole=0.,preserved_context=True)
        print('CONDITION',name,result[name],flush=True)
    assert result['s1']['rect']==result['v1']['rect']
    from diffusers.pipelines.wan.pipeline_wan_vace import prompt_clean
    lens=[len(pipe.tokenizer(prompt_clean(x))['input_ids']) for x in (PROMPT,NEG)]
    assert max(lens)<512
    assert pipe.scheduler.config.flow_shift==3.0
    pipe.scheduler.set_timesteps(SETTINGS['num_inference_steps'],device='cpu')
    assert len(pipe.scheduler.timesteps)==SETTINGS['num_inference_steps']
    if complete:
        facts=inventory(pipe)
        stamp=dict(conditions=result,weights=facts,torch=torch.__version__,transformers=transformers.__version__,
                   diffusers=diffusers.__version__,accelerate=accelerate.__version__,text_lengths=lens,
                   generation=False,inputs=PIN,controls=ALT,settings=SETTINGS,seed=SEED,code=digest(Path(__file__).read_bytes()),
                   implementation=digest(Path(inspect.getfile(WanVACEPipeline)).read_bytes()),
                   model=digest((H/'wan.json').read_bytes()))
        print('CPU_VERIFIED',save(H/'preflight.json',stamp),facts)
    print('CONDITION_OK',lens)
def generate(cases,stage):
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    proof=json.loads((H/'preflight.json').read_bytes())
    assert proof['code']==digest(Path(__file__).read_bytes()) and proof['inputs']==PIN and proof['controls']==ALT
    assert proof['implementation']==digest(Path(inspect.getfile(WanVACEPipeline)).read_bytes())
    assert proof['model']==digest((H/'wan.json').read_bytes())
    assert torch.cuda.is_bf16_supported()
    assert shutil.disk_usage(D).free>12_000_000_000
    dest=D/'predictions'
    if stage!='singles':
        approved=json.loads((dest/'review.json').read_bytes())
        assert approved['singles']==digest((dest/'singles.json').read_bytes()) and approved['approved'] is True
    vae=AutoencoderKLWan.from_pretrained(OUT/'vae',local_files_only=True,torch_dtype=torch.float32)
    pipe=WanVACEPipeline.from_pretrained(OUT,vae=vae,local_files_only=True,torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    report={}
    for k in GROUPS[stage]:
        p=pack(cases[k])
        for mode in ('keep','hole'):
            folder=dest/mode/k
            if (folder/'receipt.json').exists():
                row=json.loads((folder/'receipt.json').read_bytes())
                assert row['proof']==digest((H/'preflight.json').read_bytes())
                assert all(digest((folder/n).read_bytes())==h for n,h in row['files'].items())
            else:
                folder.mkdir(parents=True,exist_ok=True)
                rng=torch.Generator(device='cpu').manual_seed(SEED)
                torch.cuda.reset_peak_memory_stats()
                t=time.monotonic()
                with torch.inference_mode():
                    pred=pipe(**options(p,mode),generator=rng,output_type='np').frames[0]
                out=composite(p,pred)
                names={}
                for i,img in enumerate(out):
                    for suff,array in [('',img),('_proposal',np.rint(pred[i].clip(0,1)*255).astype('u1'))]:
                        name=f'{i:03}{suff}.png';f=folder/name
                        tmp=io.BytesIO();Image.fromarray(array).save(tmp,format='PNG')
                        if f.exists():assert f.read_bytes()==tmp.getvalue()
                        else:f.write_bytes(tmp.getvalue())
                        names[name]=digest(tmp.getvalue())
                row=dict(case=k,mode=mode,seed=SEED,seconds=time.monotonic()-t,files=names,
                         peak=torch.cuda.max_memory_allocated(),protected_changes=0,proof=digest((H/'preflight.json').read_bytes()))
                save(folder/'receipt.json',row)
            report[k+'/'+mode]=row
    print('GENERATED',save(dest/(stage+'.json'),report))
if __name__=='__main__':
    assert __debug__ and sys.flags.isolated and shutil.disk_usage(D).free>10**10
    a=argparse.ArgumentParser();g=a.add_mutually_exclusive_group()
    g.add_argument('--generate',choices=GROUPS)
    g.add_argument('--conditions-only',action='store_true')
    flags=a.parse_args()
    raw=(I/'manifest.json').read_bytes();assert digest(raw)==PIN
    cases={c['id']:c for c in json.loads(raw)['cases']}
    alt=(D/'controls/manifest.json').read_bytes();assert digest(alt)==ALT
    cases.update({c['id']:c for c in json.loads(alt)['cases']})
    assert set(cases)=={x for group in GROUPS.values() for x in group}
    if flags.generate:generate(cases,flags.generate)
    else:dry(cases,not flags.conditions_only)
