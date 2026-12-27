"""Render physical scene-065 cameras without changing the archived OmniRe model.
Use the S1 held-out frames. OmniRe was fitted to every one of these frames.
"""
import fcntl, hashlib, json, os, sys, time
from pathlib import Path

A = Path(__file__).resolve().parent
G = Path('/root/autodl-tmp/_wsjob/s1_registration_20261227/omni')
U = A.parents[1] / 'scene065_consistency_20261221/omni'
O = Path(os.environ['OMNI_ROOT'])
C = G / 'cache/full_040000.pt'
R = G / 'renders'
P = O / 'plan.json'
assert __debug__ and sys.argv[1:] in (['cpu'], ['gpu'])
CPU = sys.argv[1] == 'cpu'
if CPU:
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
sys.path.insert(0, str(U))

def check(p, expected):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    assert h.hexdigest() == expected, p
    return expected

sources = {
    'plan': check(P,'9901c539af718c2e4e5177794f1cb412a8715d782ecb65abacc0418098d4ff66'),
    'original': check(U/'render40.py','e5178cbaad4b74cd418462dc734582401b9d643d73a1ba80f0b0bc5f1cf164f6'),
    'binding': check(U/'bind_gsplat.py','ec825bc7c0472acc23106b5e60f1b67f03e613b94d1eb12e7f4d5086097801ae'),
    'queries': check(O/'legacy_deps/render_queries.py','07df78d129e3b9573dfabbfafae7536dd12f192ed3ad0e760858ed6b2010dacd'),
    'trainer': check(O/'runtime/vendor/drivestudio/models/trainers/scene_graph.py','4c94df493049ce98fcb98c31209eb3e6e4e616d94e7d961f8fd7c4badfdd509c'),
    'base': check(O/'runtime/vendor/drivestudio/models/trainers/base.py','c72ee5cec9240e8ac6a2a48ea87d64ee4920a6d8fddb67ec5eda58efb842bfdb'),
    'rasterizer': check(O/'legacy_deps/gsplat/rendering.py','e6fc2ffe4a038d8f874288c59055ddf117ef57450a66f73d4112d26c337df776'),
    'checkpoint': check(C,'a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911')
}
import render40 as old
from render40 import torch, np, Image, inputs, sha, read, emit, OmegaConf, device, import_str
sources.update(script=sha(__file__), launcher=sha(A/'run.sh'))
assert Path(old.__file__).resolve() == (U/'render40.py').resolve()
cams = ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
def name(r):
    return '%03d_%s' % (r['raw'],r['camera'])

def twice(r):
    k = np.asarray(r['K'],dtype=np.float64)
    assert r['width']==480 and r['height']==320
    return dict(r, width=960, height=640, K=(np.diag([2.,2.,1.])@k).tolist())

def references(rows):
    archive = read(O/'renders/complete.json')
    assert archive['checkpoint']==sources['checkpoint'] and archive['plan']==sources['plan']
    records = {name(r):r for r in archive['rows']}
    selected = [(r,records[name(r)]) for r in rows if r['raw'] in (44,159)]
    assert len(selected)==6
    for r,rec in selected:
        f=O/'renders'/(name(r)+'.png')
        assert rec['path']==str(f) and sha(f)==rec['sha256']
        with Image.open(f) as im:
            assert im.size==(480,320) and im.mode=='RGB'
            assert hashlib.sha256(im.tobytes()).hexdigest()==rec['rgb']
    return selected

def store(r,rgb,z,a):
    base = R/name(r)
    f = base.with_suffix('.png')
    p = base.with_suffix('.npz')
    buf = base.with_suffix('.tmp')
    Image.fromarray(rgb).save(buf,format='PNG',compress_level=1)
    with Image.open(buf) as im:
        assert im.mode=='RGB' and np.array_equal(np.asarray(im),rgb)
    buf.replace(f)
    with buf.open('wb') as out:
        np.savez(out,depth=z,opacity=a)
    with np.load(buf,allow_pickle=False) as test:
        assert np.array_equal(test['depth'],z) and np.array_equal(test['opacity'],a)
    buf.replace(p)
    return dict(raw=r['raw'],camera=r['camera'],path=str(f),sha256=sha(f),
                rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),npz=str(p),npz_sha256=sha(p),
                K=r['K'],image_index=r['image_index'],depth_range=[float(z.min()),float(z.max())],
                opacity_range=[float(a.min()),float(a.max())])

@torch.no_grad()
def main():
    start = time.monotonic()
    plan = read(P)
    assert plan['checkpoint']==sources['checkpoint'] and plan['omni_split']==[597,0]
    assert plan['s1_split']==[480,117] and len(plan['rows'])==597
    rows = [r for r in plan['rows'] if not r['s1_train']]
    assert len(rows)==117 and {(r['raw'],r['camera']) for r in rows}=={(i,c) for i in range(4,199,5) for c in cams}
    full = [twice(r) for r in rows]
    for r in full:
        assert abs(r['native_frame_normed_time']-r['raw']/198)<1e-7
    refs = references(rows)
    data = torch.load(str(C),map_location='cpu',mmap=True,weights_only=False)
    assert data['schema']=='OmniRe.full_state.v1' and data['next_step']==40001 and data['model']['step']==40000
    cfg = OmegaConf.create(data['config'])
    assert cfg.data.pixel_source.test_image_stride==0
    for k in list(cfg.model):
        if k not in data['model']['models']:
            cfg.model.pop(k)
    assert set(cfg.model)==set(data['model']['models'])
    cls = import_str(cfg.trainer.type)
    assert cls.__name__=='MultiTrainer'
    torch.set_num_threads(2)
    info = dict(sources=sources,checkpoint=plan['checkpoint'],source=plan['source_40k'],
        camera='same exposure pose and image index as plan, K960=diag(2,2,1) @ K480',
        dynamic_time='native raw/198',novel_view=True,steps=40000,trained_on_all_597=True,
        split='S1 held-out 39 times, fitted by OmniRe',model_updates=0,views=117,
        depth='gsplat RGB+ED, optical-axis expected z in m = sum(T alpha z) / max(sum(T alpha),1e-10)',
        opacity='accumulated Gaussian opacity, sky excluded',arrays='float32 [640,960], keys depth and opacity',
        camera_sha256=hashlib.sha256(json.dumps(full,sort_keys=True).encode()).hexdigest())
    if CPU:
        for r,ref in refs:
            h = twice(r)
            im,cam = inputs(h,r['raw'],'native',device='cpu')
            assert im['viewdirs'].shape==(640,960,3) and torch.isfinite(im['viewdirs']).all()
            assert np.allclose(cam['intrinsics'].numpy(),h['K'])
            assert np.allclose(cam['camera_to_world'].numpy(),r['T_omnire_from_camera'])
            assert int(im['img_idx'][0,0])==r['image_index']
        assert not torch.cuda.is_initialized()
        emit(G/'cpu.json',dict(info=info,references=[v['sha256'] for _,v in refs],cpu_rays=6,gpu_forwards=0))
        print('CPU_PASS',len(rows),len(refs))
        return
    assert read(G/'cpu.json')['info']==info
    gpu,free = old.hardware()
    assert int(free)>5500
    R.mkdir(exist_ok=True)
    assert not (G/'complete.json').exists(), 'Already complete'
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.manual_seed(0)
    trainer=cls(**cfg.trainer,num_timesteps=199,model_config=cfg.model,
                num_train_images=597,num_full_images=597,test_set_indices=[],
                scene_aabb=data['scene_aabb'],device=torch.device('cuda'))
    trainer.load_state_dict(device(data['model']),strict=True)
    trainer.set_eval()
    trainer.render_each_class=False
    assert not getattr(trainer,'optimizer',None)
    del data
    print('LOADED',gpu)
    def forward(r):
        im,cam=inputs(r,r['raw'],'native')
        out=trainer(im,cam,novel_view=True)
        assert int(trainer.cur_frame)==r['raw']
        h,w = r['height'],r['width']
        assert all(torch.isfinite(out[k]).all() for k in ('rgb','depth','opacity'))
        rgb=(out['rgb'].cpu().clamp(0,1).numpy()*255).round().astype(np.uint8)
        z=out['depth'].reshape(h,w).float().contiguous().cpu().numpy()
        a=out['opacity'].reshape(h,w).float().contiguous().cpu().numpy()
        assert rgb.shape==(h,w,3) and z.min()>=0 and a.min()>=-1e-5 and a.max()<=1+1e-5
        return rgb,z,a
    replay=[]
    for r,ref in refs:
        rgb,_,_=forward(r)
        with Image.open(ref['path']) as target:
            delta=abs(rgb.astype(np.int16)-np.asarray(target))
        audit=dict(raw=r['raw'],camera=r['camera'],max=int(delta.max()),mae=float(delta.mean()),
                   changed=int(np.count_nonzero(delta)),source_sha256=ref['sha256'])
        print('REPLAY',audit)
        assert audit['max']<=2 and audit['mae']<.001
        replay.append(audit)
    emit(G/'replay.json',dict(rows=replay,script=sources['script']))
    results=[]
    for r in full:
        results.append(store(r,*forward(r)))
        if len(results)%15==0:
            print('DONE',len(results),round(time.monotonic()-start,2))
    assert len(results)==117 and len({r['rgb'] for r in results})==117
    emit(G/'complete.json',dict(**info,gpu=gpu,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
         rows=results,replay=replay,calls=123,elapsed=time.monotonic()-start,
         peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated()))
    print('PASS',len(results),len(replay),round(time.monotonic()-start,2))

if __name__=='__main__':
    with (G/'render.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
