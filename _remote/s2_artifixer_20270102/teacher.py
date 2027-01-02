"""CPU-only S1 initialization and disposable round-trip test for torch.distributed.checkpoint."""
import argparse,sys,os,subprocess,tempfile,shutil,hashlib,contextlib,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage import H,E,base,ART,WAN,CK,PIN,SOURCE,room,sha,save
SRC=E/'ArtiFixer'
assert __debug__ and sys.flags.isolated and not Path('/dev/nvidia0').exists()
def git(*args):return subprocess.check_output(['git','-C',str(SRC),*args],text=True).strip()
assert git('rev-parse','HEAD')==SOURCE and not git('status','--porcelain','--untracked-files=no')
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
sys.path.insert(0,str(SRC))
import torch,torch.distributed.checkpoint as dcp,diffusers
from model_training.net.wan_transformer import ArtifixerTransformer
from model_training.checkpoint_metadata import resolve_camera_pose_alignment,write_checkpoint_metadata
from model_eval.checkpoint_loading import load_model_weights_from_pt,eval_pipe_build_context
from diffusers import WanTransformer3DModel,AutoencoderKLWan
from argparse import Namespace
pt=base(ART)/CK
def model():
    config=WanTransformer3DModel.load_config(str(base(WAN)/'transformer'),local_files_only=True)
    vae=AutoencoderKLWan.load_config(str(base(WAN)/'vae'),local_files_only=True)
    assert config['num_layers']==30 and config['num_attention_heads']==12
    with eval_pipe_build_context(Namespace(checkpoint=pt)):
        vae=AutoencoderKLWan.from_config(vae).config
        core=WanTransformer3DModel.from_config(config)
        net=ArtifixerTransformer(core.train(),frames_per_block=None,use_kv_cache_attention=False,
           vae_scale_factor_spatial=vae['scale_factor_spatial'],vae_scale_factor_temporal=vae['scale_factor_temporal'],
           gradient_checkpointing=True,checkpoint_every_n_blocks=1)
    return net
def inventory(items):
    out=hashlib.sha256();n=0
    for key,t in sorted(items.items()):
        assert t.is_contiguous() and t.device.type=='cpu' and t.dtype==torch.float32,key
        out.update((key+' '+str(list(t.shape))+'\n').encode())
        for a in t.detach().reshape(-1).split(1<<20):
            assert torch.isfinite(a).all(),key
            out.update(memoryview(a.numpy()).cast('B'))
        n+=t.numel()
    return n,out.hexdigest()
def verify(folder,sd,expected):
    assert resolve_camera_pose_alignment(folder,WAN)=='mean'
    reader=dcp.FileSystemReader(folder)
    names=reader.read_metadata().state_dict_metadata
    assert set(names)=={'model.'+n for n in sd}
    # Bound peak anonymous memory. Restore in chunks to independent FP32 CPU tensors.
    batch={};size=0;total=0
    keys=list(sd)
    for key,t in sd.items():
        batch[key]=torch.empty_like(t,device='cpu');size+=t.nbytes
        if size<480_000_000 and key!=keys[-1]:continue
        room()
        dcp.load({'model':batch},storage_reader=dcp.FileSystemReader(folder),no_dist=True)
        for n,b in batch.items():
            assert torch.equal(b,sd[n]),n
            total+=b.numel()
        del b
        batch={};size=0
    assert total==expected
    return len(names)
def main(persist):
    assert diffusers.__version__=='0.39.0' and room()>25_000_000_000
    assert sha(pt)==PIN and resolve_camera_pose_alignment(pt,WAN)=='mean'
    net=model()
    print('empty',len(net.state_dict()))
    load_model_weights_from_pt(net,pt,device='cpu',dtype=torch.float32)
    assert not any(p.is_meta for p in net.parameters())
    sd=net.state_dict()
    count,h=inventory(sd)
    print('strict + finite',len(sd),count,h,room())
    assert count==1678749760 and sum(p.numel() for p in net.parameters() if p.requires_grad)==count
    target=E/'warmstart'/'pytorch_model_fsdp_0'
    if persist:assert not target.exists()
    with tempfile.TemporaryDirectory(dir=E,prefix='dcp-check-') as root:
        f=Path(root)/'pytorch_model_fsdp_0'
        dcp.save({'model':sd},checkpoint_id=f,no_dist=True)
        write_checkpoint_metadata(f,{'camera_pose_alignment':'mean'})
        print('saved',room())
        n=verify(f,sd,count)
        print('equal',n,room())
        if persist:
            target.parent.mkdir(exist_ok=True)
            assert not target.exists()
            f.rename(target)
    out=dict(source=SOURCE,model=ART,weights=CK,sha256=PIN,keys=len(sd),parameters=count,fp32_finite=True,
             state_digest=h,dcp_keys=n,dcp_model_equal=True,pose='mean',optimizer_restored=False,updates=0,
             torch=torch.__version__,diffusers=diffusers.__version__)
    save(H/'teacher.json',out)
    print('PASS',room())
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--persist',action='store_true')
    main(a.parse_args().persist)
