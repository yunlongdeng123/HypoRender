#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Reproduce the OmniRe-noSMPL 40K physical 960x640 reference. CPU check never renders.

CUDA_VISIBLE_DEVICES='' ./render_omni597.py --check
EXPECTED_BOOT=$(cat /proc/sys/kernel/random/boot_id) CUDA_VISIBLE_DEVICES=0 ./render_omni597.py --gpu
CUDA_VISIBLE_DEVICES='' ./render_omni597.py --verify

GPU defaults to 480 new renders, 117 archived RGB files, six additional 960 replay probes.
--rerender-all uses a separate Omni40All directory and regenerates all 597.
"""
import argparse, fcntl, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

if not __debug__:
    raise RuntimeError('Assertions required')
if '--gpu' not in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','MAX_JOBS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
SRC=Path(__file__).resolve()
HERE=SRC.parent
R=HERE.parent
W=Path('/root/autodl-tmp/_wsjob')
WORK=W/HERE.name
O=W/'scene065_consistency_20261221/omni'
U=R/'scene065_consistency_20261221/omni'
G=W/'s1_registration_20261227/omni'
P=O/'plan.json'
C=G/'cache/full_040000.pt'
H=W/'s1_h35_20261227/coord/scene'
SLOT=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
T=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
CPU=HERE/'omni597_cpu.json'
CHECKPOINT='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
VENDOR=O/'runtime/vendor/drivestudio'
PINS={P:'9901c539af718c2e4e5177794f1cb412a8715d782ecb65abacc0418098d4ff66',
  U/'render40.py':'e5178cbaad4b74cd418462dc734582401b9d643d73a1ba80f0b0bc5f1cf164f6',
  U/'bind_gsplat.py':'ec825bc7c0472acc23106b5e60f1b67f03e613b94d1eb12e7f4d5086097801ae',
  O/'legacy_deps/render_queries.py':'07df78d129e3b9573dfabbfafae7536dd12f192ed3ad0e760858ed6b2010dacd',
  O/'legacy_deps/gpu_engine.py':'b8bd2cbef2ebf6c62ab47b46897d4529bb92a5ed1e466961f73d144f402b089d',
  O/'legacy_deps/gsplat/rendering.py':'e6fc2ffe4a038d8f874288c59055ddf117ef57450a66f73d4112d26c337df776',
  O/'legacy_deps/torch_extensions/gsplat_cuda/gsplat_cuda.so':'3f13b4c5d26899a10e9079d31813f501d27243df8ca87b822bc663a7bfe9a151',
  VENDOR/'models/trainers/scene_graph.py':'4c94df493049ce98fcb98c31209eb3e6e4e616d94e7d961f8fd7c4badfdd509c',
  VENDOR/'models/trainers/base.py':'c72ee5cec9240e8ac6a2a48ea87d64ee4920a6d8fddb67ec5eda58efb842bfdb',
  VENDOR/'datasets/base/pixel_source.py':'88b7cc265432ef2917b4c6b15ee8a225778fb6cc7324fa0bb8df029d20cd2660',
  R/'s1_registration_20261227/omni/render960.py':'31687ce7c5186d2182079d0e7893e6789dee1ebc82411ce8da700cc96eccd0bc',
  O/'renders/complete.json':'7dc2b8bb7db2aff2a3e4ce455abfbe2ceb7814a321257c3b38d73a11c5f31017',
  G/'complete.json':'4e53f8878aae5f8788daa05a50dc9b7795d305979792434d2648350ee7ef7f89',
  H/'views.json':'e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b',
  H/'offsets.json':'22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def blob(p,data):
    assert not p.is_symlink()
    if p.exists():
        assert p.read_bytes()==data,('preserve existing evidence',p)
    else:
        with tempfile.NamedTemporaryFile(dir=p.parent) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name,p)

def write(p,obj):
    blob(p,(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode())

def space():
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE','/cloud/cloud-s3fs']).strip()==b'fuse.s3fs'
    for path in (Path('/'),HERE,WORK):
        assert path.resolve()==path and shutil.disk_usage(path).free>11_250_000_000

def key(row):
    return f"{row['raw']:03}_{row['camera']}.png"

def runtime(temp):
    os.environ.update(OMNI_ROOT=str(O),OMNI_RUNTIME=str(O/'runtime'),OMNI_VENDOR=str(VENDOR),
        HOME=str(temp),XDG_CACHE_HOME=str(temp),TMPDIR=str(temp),CUDA_CACHE_PATH=str(temp),
        TORCH_EXTENSIONS_DIR=str(temp),MPLCONFIGDIR=str(temp),TORCH_HOME=str(temp),
        CUDA_HOME=str(W/'scene065_cut_20261219/trackerlab/sparsedrive/cuda'),
        TORCH_CUDA_ARCH_LIST='8.9',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    tempfile.tempdir=str(temp)
    sys.path[:0]=[str(d) for d in (U,VENDOR,O/'runtime/packages',O/'legacy_deps',
                    O/'legacy_deps/lib/python3.9/site-packages',O/'legacy_deps/site-packages')]
    import render40 as old
    assert Path(old.__file__)==U/'render40.py'
    assert Path(sys.modules['render_queries'].__file__)==O/'legacy_deps/render_queries.py'
    old.torch.set_num_threads(1)
    old.torch.set_num_interop_threads(1)
    assert not old.torch.cuda.is_initialized()
    return old

def cameras():
    import numpy as np
    plan=read(P)
    old=read(G/'complete.json')
    assert plan['checkpoint']==old['checkpoint']==CHECKPOINT and plan['omni_split']==[597,0]
    assert old['trained_on_all_597'] and old['steps']==40000 and old['model_updates']==0
    assert plan['s1_split']==[480,117] and len(plan['rows'])==597
    rows=plan['rows']
    seen={key(v):v for v in old['rows']}
    refs={key(v):v for v in read(H/'views.json')}
    offsets=read(H/'offsets.json')['dz_m']
    assert len(seen)==117 and len(refs)==597
    full=[]
    for index,r in enumerate(rows):
        i,c=r['raw'],r['camera']
        assert i==index//3 and c==CAMS[index%3] and r['image_index']==index
        assert r['width']==480 and r['height']==320 and r['s1_train']==(i%5!=4)
        assert abs(r['native_frame_normed_time']-i/198)<1.e-7
        v=refs[key(r)]
        assert v['K']==r['K'] and abs(v['timestamp_s']-r['timestamp_s'])<1.e-8
        tr=np.array(r['T_source_world_from_camera'])
        tr[2,3]+=offsets[i]
        np.testing.assert_allclose(tr,v['T_source_world_from_camera'],atol=1e-9,rtol=0)
        k=(np.diag([2.,2.,1.])@r['K']).tolist()
        assert (key(r) in seen)==(i%5==4)
        if key(r) in seen:
            a=seen[key(r)]
            assert a['K']==k and a['image_index']==index and a['path']==str(G/'renders'/key(r))
        full.append(dict(r,K=k,width=960,height=640))
    return full,seen

def image(p,expected=None):
    from PIL import Image
    import io
    data=p.read_bytes()
    h=hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        assert im.format=='PNG' and im.mode=='RGB' and im.size==(960,640)
        pixel=hashlib.sha256(im.tobytes()).hexdigest()
    if expected:
        assert expected['sha256']==h and expected['rgb']==pixel
    return h,pixel

def binding(rows):
    return dict(script=sha(SRC),checkpoint=CHECKPOINT,inputs={str(k):v for k,v in PINS.items()},
        cameras=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
        source_manifest=PINS[G/'complete.json'],views_sha=PINS[H/'views.json'],training_views=597,
        training_split='all_597',resolution=[960,640],views=597,optimizer_updates=0,step=40000,
        checkpoint_path=str(C),clock='raw/198',novel_view=True,physical=True,legacy_front=False)

def model(old):
    torch=old.torch
    assert sha(C)==CHECKPOINT
    data=torch.load(str(C),map_location='cpu',mmap=True,weights_only=False)
    assert data['schema']=='OmniRe.full_state.v1' and data['next_step']==40001 and data['model']['step']==40000
    cfg=old.OmegaConf.create(data['config'])
    assert cfg.data.pixel_source.test_image_stride==0
    for k in list(cfg.model):
        if k not in data['model']['models']:
            cfg.model.pop(k)
    assert set(cfg.model)==set(data['model']['models'])
    cls=old.import_str(cfg.trainer.type)
    assert cls.__name__=='MultiTrainer'
    assert not torch.cuda.is_initialized()
    return cls,cfg,data

def cpu(old,rows,seen,info):
    import numpy as np
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    cls,cfg,data=model(old)
    print('CHECKPOINT_VERIFIED',CHECKPOINT,flush=True)
    del data
    for name,v in seen.items():
        image(G/'renders'/name,v)
    refs=[r for r in rows if r['raw'] in (0,44,79,159,198)]
    for r in refs:
        im,cam=old.inputs(r,r['raw'],'native',device='cpu')
        assert im['viewdirs'].shape==(640,960,3) and old.torch.isfinite(im['viewdirs']).all()
        assert np.allclose(cam['intrinsics'].numpy(),r['K'])
        assert np.allclose(cam['camera_to_world'].numpy(),r['T_omnire_from_camera'])
        assert int(im['img_idx'][0,0])==r['image_index']
    assert not old.torch.cuda.is_initialized()
    write(CPU,dict(status='CPU_PASS',info=info,checked_existing=117,missing_native=480,
                   rgb_predictions=0,cuda_initialized=False,ray_tests=len(refs),grid_views=len(rows)))
    print('CPU_PASS',CPU,sha(CPU),flush=True)

def validate(out,info,rows,seen,fresh):
    m=read(out/'manifest.json')
    assert all(m[k]==v for k,v in info.items()) and m['status']=='PASS'
    assert m['cpu']==sha(CPU) and m['rendered']==(597 if fresh else 480) and m['reused']==(0 if fresh else 117)
    assert len(m['replay'])==6 and set(m['files'])=={key(r) for r in rows}
    assert {p.name for p in out.glob('*.png')}==set(m['files'])
    pixels=set()
    for r in rows:
        name=key(r)
        v=m['files'][name]
        h,raw=image(out/name)
        assert h==v['native'] and raw==v['rgb'] and v['camera']==r['camera'] and v['raw']==r['raw']
        assert v['K']==r['K'] and v['image_index']==r['image_index'] and not v['legacy_front']
        reused=name in seen and not fresh
        assert reused==v['reused']
        if reused:
            assert h==seen[name]['sha256'] and raw==seen[name]['rgb']
        pixels.add(raw)
    assert len(pixels)==597
    print('VERIFIED',out,sha(out/'manifest.json'),flush=True)

def idle():
    def query(kind,fields):
        return subprocess.check_output(['nvidia-smi','--query-'+kind+'='+fields,
             '--format=csv,noheader,nounits'],text=True,timeout=8).strip()
    count=0
    for _ in range(15):
        assert not query('compute-apps','pid'),'A compute process is active'
        ident,free,used,util=query('gpu','uuid,memory.free,memory.used,utilization.gpu').split(',')
        count=count+1 if int(util)==0 and int(used)<512 and int(free)>5500 else 0
        if count==2:
            return ident
        time.sleep(1)
    raise RuntimeError('GPU did not become idle')

def gpu(old,rows,seen,info,out,fresh):
    import numpy as np,io
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert os.environ.get('EXPECTED_BOOT')==boot and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    assert 'H35_LOCK' not in os.environ and 'Z_SCALE_LOCK' not in os.environ
    if (out/'manifest.json').exists():
        return validate(out,info,rows,seen,fresh)
    torch=old.torch
    with SLOT.open('rb') as fd,(G/'render.lock').open('rb') as om,torch.no_grad():
        for lock in (fd,om):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic()
        cls,cfg,data=model(old)
        assert out.resolve()==out and out.parent==WORK
        out.mkdir(exist_ok=True)
        records=out/'.records'
        records.mkdir(exist_ok=True)
        assert records.resolve()==records
        write(out/'binding.json',dict(info=info,rerender_all=fresh,cpu=sha(CPU)))
        ident=idle()
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        torch.cuda.set_per_process_memory_fraction(.35)
        torch.manual_seed(0)
        trainer=cls(**cfg.trainer,num_timesteps=199,model_config=cfg.model,
                    num_train_images=597,num_full_images=597,test_set_indices=[],
                    scene_aabb=data['scene_aabb'],device=torch.device('cuda'))
        trainer.load_state_dict(old.device(data['model']),strict=True)
        trainer.set_eval()
        trainer.render_each_class=False
        assert not getattr(trainer,'optimizer',None)
        del data
        def forward(r):
            im,cam=old.inputs(r,r['raw'],'native')
            result=trainer(im,cam,novel_view=True)
            assert int(trainer.cur_frame)==r['raw']
            assert all(torch.isfinite(result[k]).all() for k in ('rgb','opacity','depth'))
            rgb=(result['rgb'].cpu().clamp(0,1).numpy()*255).round().astype(np.uint8)
            assert rgb.shape==(640,960,3)
            return rgb
        replay=[]
        for r in (r for r in rows if r['raw'] in (44,159)):
            name=key(r)
            p=G/'renders'/name
            image(p,seen[name])
            with old.Image.open(p) as im:
                delta=abs(forward(r).astype(np.int16)-np.asarray(im))
            audit=dict(name=name,peak=int(delta.max()),mae=float(delta.mean()),reference=seen[name]['sha256'])
            assert audit['peak']<=2 and audit['mae']<.001,audit
            replay.append(audit)
        assert len(replay)==6
        print('REPLAY_PASS',flush=True)
        files={}
        new=0
        for r in rows:
            name=key(r)
            dst=out/name
            receipt=records/(name+'.json')
            reused=name in seen and not fresh
            basis=dict(raw=r['raw'],camera=r['camera'],image_index=r['image_index'],K=r['K'],
                       model_timestamp=r['model_timestamp'],legacy_front=False,reused=reused)
            if receipt.exists():
                item=read(receipt)
                assert all(item[k]==v for k,v in basis.items())
                h,pixels=image(dst)
                assert item['native']==h and item['rgb']==pixels
            else:
                if reused:
                    source=(G/'renders'/name).read_bytes()
                    assert hashlib.sha256(source).hexdigest()==seen[name]['sha256']
                else:
                    arr=forward(r)
                    new+=1
                    buf=io.BytesIO()
                    old.Image.fromarray(arr).save(buf,format='PNG',compress_level=1)
                    source=buf.getvalue()
                blob(dst,source)
                h,pixels=image(dst)
                if reused:
                    assert pixels==seen[name]['rgb']
                else:
                    assert pixels==hashlib.sha256(arr.tobytes()).hexdigest()
                item=dict(basis,native=h,rgb=pixels)
                write(receipt,item)
            files[name]=item
            if len(files)%30==0:
                space()
                print('VIEWS',len(files),'NEW',new,'SECONDS',round(time.monotonic()-start,2),flush=True)
        torch.cuda.synchronize()
        assert len(files)==597 and len({v['rgb'] for v in files.values()})==597
        assert sum(v['reused'] for v in files.values())==(0 if fresh else 117)
        write(out/'manifest.json',dict(info,status='PASS',files=files,replay=replay,cpu=sha(CPU),
              rendered=597 if fresh else 480,reused=0 if fresh else 117,rendered_this_call=new,
              last_call_seconds=time.monotonic()-start,gpu=ident,boot=boot,peak=torch.cuda.max_memory_allocated()))
        validate(out,info,rows,seen,fresh)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    group=arg.add_mutually_exclusive_group(required=True)
    for opt in ('check','gpu','verify'):
        group.add_argument('--'+opt,action='store_true')
    arg.add_argument('--rerender-all',action='store_true')
    opt=arg.parse_args()
    assert Path(sys.executable).resolve()==T.resolve()
    assert all(sha(p)==h for p,h in PINS.items()),'Reference dependency changed'
    assert len(os.sched_getaffinity(0))==1 and os.nice(0)==19
    WORK.mkdir(exist_ok=True)
    space()
    out=WORK/('Omni40All' if opt.rerender_all else 'Omni40')
    rows,seen=cameras()
    info=binding(rows)
    if not opt.check:
        assert read(CPU)['info']==info and read(CPU)['status']=='CPU_PASS'
        if opt.verify:
            return validate(out,info,rows,seen,opt.rerender_all)
    with tempfile.TemporaryDirectory(dir=WORK,prefix='.omni-check-') as tmp:
        old=runtime(Path(tmp))
        if opt.check:
            cpu(old,rows,seen,info)
        else:
            gpu(old,rows,seen,info,out,opt.rerender_all)
if __name__=='__main__':
    main()

