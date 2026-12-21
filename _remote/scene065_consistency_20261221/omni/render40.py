"""Read-only OmniRe 40K physical-view inference with archive replay and bounded CUDA allocation."""
import argparse,hashlib,sys,time,os,json,subprocess,fcntl,io
from pathlib import Path
import torch,numpy as np
from PIL import Image
from omegaconf import OmegaConf
import bind_gsplat
from render_queries import inputs
from utils.misc import import_str
O=Path(os.environ['OMNI_ROOT'])
P=O/'plan.json'
G=O/'renders'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for a in iter(lambda:f.read(4<<20),b''):h.update(a)
    return h.hexdigest()
def emit(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(p)
def read(p):return json.loads(p.read_bytes())
def device(r):
    if torch.is_tensor(r):return r.cuda()
    if type(r) is dict:return {k:device(v) for k,v in r.items()}
    if isinstance(r,list):return [device(v) for v in r]
    if isinstance(r,tuple):return tuple(device(v) for v in r)
    return r
def hardware():
    return subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
@torch.no_grad()
def main(args):
    plan=read(P)
    weights=O/'full_040000.pt'
    assert sha(weights)==plan['checkpoint']=='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'
    assert len(plan['rows'])==597 and plan['omni_split']==[597,0]
    data=torch.load(str(weights),map_location='cpu',mmap=True,weights_only=False)
    assert data['schema']=='OmniRe.full_state.v1' and data['next_step']==40001 and data['model']['step']==40000
    cfg=OmegaConf.create(data['config'])
    assert cfg.data.pixel_source.test_image_stride==0
    for name in list(cfg.model):
        if name not in data['model']['models']:cfg.model.pop(name)
    assert set(cfg.model)==set(data['model']['models'])
    gpu,free=hardware()
    assert gpu==args.gpu and int(free)>=args.free
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.manual_seed(0)
    trainer=import_str(cfg.trainer.type)(**cfg.trainer,num_timesteps=199,model_config=cfg.model,
                num_train_images=597,num_full_images=597,test_set_indices=[],
                scene_aabb=data['scene_aabb'],device=torch.device('cuda'))
    trainer.load_state_dict(device(data['model']),strict=True)
    trainer.set_eval()
    trainer.render_each_class=False
    assert not getattr(trainer,'optimizer',None)
    del data
    print('LOADED',time.monotonic()-start,'reserved',torch.cuda.memory_reserved(),flush=True)
    bind=dict(checkpoint=plan['checkpoint'],plan=sha(P),script=sha(__file__),gpu=gpu,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
         source=plan['source_40k'],native_clock='raw/198',novel_view=True,canvas=[480,320],optimizer_updates=0,
         restore='strict model only, 597 fitted images, original scene AABB, no Adam or training sampler')
    if (G/'binding.json').exists():assert read(G/'binding.json')==bind
    else:emit(G/'binding.json',bind)
    rows=[]
    calls=0
    historical=[]
    def forward(r):
        nonlocal calls
        im,cam=inputs(r,r['raw'],'native')
        out=trainer(im,cam,novel_view=True)
        assert int(trainer.cur_frame)==r['raw'] and torch.isfinite(out['rgb']).all() and torch.isfinite(out['depth']).all()
        a=(out['rgb'].cpu().clamp(0,1).numpy()*255).round().astype(np.uint8)
        assert a.shape==(320,480,3)
        calls+=1
        return a
    def check_archive(r,a):
        src=O/'six'/('%s_%s.png'%(r['raw'],r['camera']))
        assert sha(src)==r['prior_png']
        target=np.asarray(Image.open(src))
        delta=abs(a.astype(np.int16)-target)
        audit=dict(raw=r['raw'],camera=r['camera'],max=int(delta.max()),mae=float(delta.mean()),changed=int(np.count_nonzero(delta)))
        print('REPLAY',audit,flush=True)
        assert audit['max']<=2 and audit['mae']<.001
        return audit
    for r in [r for r in plan['rows'] if r.get('prior_png')]:
        a=forward(r)
        historical.append(check_archive(r,a))
    assert len(historical)==18
    emit(G/'replay.json',dict(binding=bind,rows=historical))
    for j,r in enumerate(plan['rows']):
        if j%6==0 and time.monotonic()-start>=args.budget:
            print('SAFE_STOP',j,time.monotonic()-start,flush=True)
            return 20
        f=G/('%03d_%s.png'%(r['raw'],r['camera']))
        proof=f.with_suffix('.json')
        if proof.exists():
            item=read(proof)
            assert item['sha256']==sha(f) and item['raw']==r['raw'] and item['camera']==r['camera']
        else:
            a=forward(r)
            partial=f.with_suffix('.part')
            Image.fromarray(a).save(partial,format='PNG',compress_level=1)
            partial.replace(f)
            item=dict(raw=r['raw'],camera=r['camera'],path=str(f),sha256=sha(f),rgb=hashlib.sha256(a.tobytes()).hexdigest())
            emit(proof,item)
        rows.append(item)
        if j%60==2:print('COMPLETE',j+1,round(time.monotonic()-start,2),torch.cuda.max_memory_reserved(),flush=True)
    assert len(rows)==597 and len(set(r['sha256'] for r in rows))==597
    emit(G/'complete.json',dict(**bind,rows=rows,replay=sha(G/'replay.json'),calls=calls,elapsed=time.monotonic()-start,
             peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated()))
    print('PASS',len(rows),calls,round(time.monotonic()-start,2),torch.cuda.max_memory_reserved(),flush=True)
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--fraction',type=float,default=.14)
    ap.add_argument('--free',type=int,default=21900)
    ap.add_argument('--gpu',required=True)
    ap.add_argument('--budget',type=int,default=85)
    G.mkdir(exist_ok=True)
    with (O/'omni_render.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(main(ap.parse_args()))
