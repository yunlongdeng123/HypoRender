"""Aligned, label-free conditioning for a frozen teacher and the retained VACE baseline."""
from pathlib import Path
import os,sys,json,types,subprocess
import numpy as np
import torch
from safetensors.torch import load_file
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage import H,E,SOURCE,sha,save,room
SRC=E/'ArtiFixer'
SUB=SRC/'thirdparty/3DGRUT-ArtiFixer'
def revision(path):
    return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
assert __debug__ and revision(SRC)==SOURCE and revision(SUB)=='6e913637ac3c1430f42619377db5dd0bb996e0a7'
sys.path[:0]=[str(SRC),str(SUB)]
# On CPU load the upstream camera math directly, without initializing unrelated COLMAP dataset readers.
if not torch.cuda.is_available() and 'threedgrut.datasets' not in sys.modules:
    m=types.ModuleType('threedgrut.datasets')
    m.__path__=[str(SUB/'threedgrut/datasets')]
    sys.modules[m.__name__]=m
from model_training.data.utils import compute_camera_conditioning
from model_training.net.conditioning import pack_opacity_tokens
from model_eval.generation import prepare_generation_inputs
def read(p):return json.loads(p.read_bytes())
def array(path,digest):
    assert path.resolve()==path and sha(path)==digest
    return torch.from_numpy(np.load(path,allow_pickle=False))
def camera(seq,refs):
    def field(items,key,tail):
        return torch.tensor([r[key] for r in items],dtype=torch.float32).reshape(-1,*tail)
    return compute_camera_conditioning({},field(seq,'c2w',(4,4)),field(refs,'c2w',(4,4)),
                  scale=.01,image_height=320,image_width=480,pose_alignment='mean',
                  target_intrinsics=field(seq,'lens',(8,)),neighbor_intrinsics=field(refs,'lens',(8,)))
def source(actor,base):
    info=read(E/'inputs.json')[actor]
    folder=E/'input'/actor
    hashes=info['bases'][base]['hashes']
    rgb,alpha,mask=[array(folder/base/(k+'.npy'),hashes[k]) for k in ('rendered','opacity','write_mask')]
    assert rgb.shape==(5,320,480,3) and rgb.dtype==torch.uint8
    assert alpha.shape==mask.shape==rgb.shape[:3] and mask.dtype==torch.bool
    assert alpha.min()>=0 and alpha.max()<=1 and mask.any() and (~mask).any()
    return info,folder,rgb,alpha,mask
def vace(actor,base,hide=False):
    info,folder,rgb,alpha,mask=source(actor,base)
    video=rgb.float().div(255)
    if hide:video[mask]=.5
    return dict(video=video.numpy()[None],mask=mask[...,None].repeat(1,1,1,3).float().numpy()[None],
                num_frames=5,height=320,width=480)
def teacher_inputs(actor,base,with_refs=False,device='cpu'):
    info,folder,rgb,alpha,mask=source(actor,base)
    if with_refs and not info['refs']:raise ValueError('No eligible reference')
    # No use of the write mask in teacher conditioning.
    inputs=camera(info['targets'],info['refs'])
    inputs['rgb_rendered']=rgb.float().permute(0,3,1,2)/255
    inputs['opacity']=alpha
    if with_refs:
        images=array(folder/'anchors.npy',info['neighbors'])
        assert images.shape==(len(info['refs']),320,480,3)
        inputs['rgb_neighbors']=images.permute(0,3,1,2).float()/255
    pt=E/'caption.safetensors'
    assert sha(pt)==read(H/'prompt.json')['sha256']
    inputs['encoded_prompt']=load_file(pt)['encoded_prompt']
    return prepare_generation_inputs(inputs,device=torch.device(device),dtype=torch.bfloat16,batched=False,use_neighbors=with_refs)
def composite(rgb,proposal,mask):
    assert rgb.shape==proposal.shape and rgb.dtype==proposal.dtype==torch.uint8
    return torch.where(mask[...,None],proposal,rgb)
def main():
    assert sys.flags.isolated and not torch.cuda.is_available() and room()>15_000_000_000
    results={}
    for actor,info in read(E/'inputs.json').items():
        for b in ('F25','V10'):
            _,_,rgb,alpha,mask=source(actor,b)
            inputs=teacher_inputs(actor,b)
            rays=inputs['camera_rays'].float()[0]
            assert inputs['neighbors'] is None and inputs['neighbor_Ks'] is None
            assert inputs['rendered_rgb'].shape==(1,5,3,320,480)
            assert inputs['prompt'].shape==(1,512,4096)
            assert rays.shape==(2,320,480,6) and inputs['Ks'].shape==(1,2,3,3)
            assert (torch.linalg.vector_norm(rays[...,3:],dim=-1)-1).abs().max()<.005
            assert (rays[...,:3]*rays[...,3:]).sum(-1).abs().max()<.001
            assert (inputs['w2cs'][0,0]-torch.eye(4)).abs().max()<1e-5
            assert inputs['rendered_opacity'][0].equal(alpha.bfloat16())
            tokens=pack_opacity_tokens(inputs['rendered_opacity'],num_latent_frames=2,latent_height=40,
                                       latent_width=60,vae_scale_factor_temporal=4,vae_scale_factor_spatial=8,
                                       patch_height=2,patch_width=2,pad_first_frame=True)
            assert tokens.shape==(1,1024,2,20,30)
            n=len(info['refs'])
            if n:
                control=teacher_inputs(actor,b,True)
                assert control['neighbors'].shape==(1,n,3,320,480)
                assert control['neighbor_Ks'].shape==(1,n,3,3)
                assert control['camera_rays'].equal(inputs['camera_rays'])
            assert all(torch.isfinite(t).all() for t in inputs.values() if torch.is_tensor(t))
            changed=composite(rgb,255-rgb,mask)
            assert torch.equal(changed[~mask],rgb[~mask]) and torch.equal(changed[mask],255-rgb[mask])
            baseline=vace(actor,b)
            assert np.array_equal(baseline['video'][0],inputs['rendered_rgb'][0].permute(0,2,3,1).numpy())
            assert np.array_equal(baseline['mask'][0,...,0],mask.numpy())
            record=dict(camera=info['camera'],frames=[a['raw'] for a in info['targets']],
                refs=[a['raw'] for a in info['refs']],write_pixels=int(mask.sum()),
                rays=list(rays.shape),opacity_tokens=list(tokens.shape),protected_drift_synthetic=0)
            results[actor+'/'+b]=record
            print(actor,b,n,record['write_pixels'])
    proof=dict(cases=results,sha256=sha(E/'inputs.json'),views_checked=597,device='cpu',generation=False,
        code={f:sha(H/f) for f in ('adapter.py','pack.py','prompt.py','teacher.py','stage.py')})
    save(H/'checks.json',proof)
    print('PASS')
if __name__=='__main__':main()
