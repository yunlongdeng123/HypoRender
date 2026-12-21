"""Waymo 692, dual-input ReCamDriving with complete 198-frame coverage per camera.

Run with the ReCam interpreter. The shared GPU lock belongs to the parent
scheduler. This worker only serializes its own tasks. The check stage never
loads a model or initializes CUDA. Source and condition are distinct roles.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image, __version__ as PIL_VERSION

HOME = Path(__file__).resolve().parent
WORK = Path('/root/autodl-tmp/_wsjob')
REC = WORK / 'NovelView_video_priors_20261209'
SRC = REC / 'vendor/ReCamDriving/src'
CACHE = WORK / 'scene065_consistency_20261221/generation/ssd'
SSD = HOME / 'recam_state'
FINAL = HOME / 'recam'
CHECKPOINTS = {
    'model': ('ReCamDriving.ckpt', '873c9836f729d242414ad0f2d9dbaa85eff2963cf0879a1c46d03c3d2216c1e6'),
    'vae': ('Wan2.1_VAE.pth', '38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981'),
}
VENDOR_SHA = 'c66471185793acb7bafafdc472b1780a9d354f1fc1d331d2aab482db24b7b612'
RAW_SIZE = (960,640)
PADDED_SIZE = (832,480)
CAMERAS = (0,1,2)
STARTS = (0,77)
COUNT, LENGTH, CUT = 198,121,99
RECIPE = dict(
    scene='Waymo-692', source='qwen', condition='native', source_wh=[960,640],
    recam_wh=[832,480], active_wh=[720,480], reflect_pad_lr=[56,56],
    resize='PIL LANCZOS', lateral_offset_m=0., cut_raw=CUT,
    windows=[[0,120],[77,197]], steps=50, seed=0, camera_order=['front','front_left','front_right'],
    fps=10, frame_count=COUNT, dual_input=True, optimizer_updates=0)
sys.path.insert(0, str(SRC))


def require(ok, what):
    if not ok:
        raise RuntimeError(str(what))


def read(p):
    return json.loads(Path(p).read_bytes())


def encode(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')


def key(data):
    return hashlib.sha256(encode(data)).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(f'.{os.getpid()}.{time.time_ns()}.tmp')
    with tmp.open('xb') as f:
        f.write(encode(data)+b'\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def png(path, info=None):
    if info is not None:
        require(sha(path)==info['sha256'],('PNG checksum',path))
    with Image.open(path) as im:
        require(im.format=='PNG' and im.size==RAW_SIZE and im.mode=='RGB',('PNG type',path))
        out=im.copy()
    if info is not None:
        require(hashlib.sha256(out.tobytes()).hexdigest()==info['rgb_sha256'],('pixels',path))
    return out


def canvas(image):
    """Preserve the full source FOV and avoid any vendor centre crop."""
    require(image.size==RAW_SIZE and image.mode=='RGB','960x640 RGB required')
    small=image.resize((720,480), Image.Resampling.LANCZOS)
    return Image.fromarray(np.pad(np.asarray(small),((0,0),(56,56),(0,0)),mode='reflect'))


def unpad(image):
    require(image.size==PADDED_SIZE and image.mode=='RGB','ReCam output must be RGB 832x480')
    return image.crop((56,0,776,480)).resize(RAW_SIZE,Image.Resampling.LANCZOS)


def sensor_frame(c,n):
    return Path(str(c))/f'{n:03d}.png'


def source_index(doc, folder):
    indexed={}
    for row in doc['rows']:
        c,n=row['camera'],row['raw']
        require(type(c)==int and c in CAMERAS and type(n)==int and 0<=n<COUNT,('time/camera',c,n))
        require((c,n) not in indexed,('duplicate observation',c,n))
        canonical=HOME/folder/sensor_frame(c,n)
        named=Path(row['path'])
        require(named==canonical or named==canonical.relative_to(HOME) or named==sensor_frame(c,n),
                ('unexpected path',named,canonical))
        indexed[c,n]=dict(path=str(canonical),sha256=row['sha256'],rgb_sha256=row['rgb_sha256'])
        if folder=='qwen':
            indexed[c,n]['native_sha256']=row['native_sha256']
    require(len(indexed)==3*COUNT,('coverage',folder,len(indexed)))
    return indexed


def inputs():
    data={}
    manifests={}
    for folder in ('native','qwen'):
        manifest=HOME/folder/'manifest.json'
        manifests[folder]=sha(manifest)
        doc=read(manifest)
        if folder=='native':
            require(doc['source']=='dense_40k' and doc['step']==40000 and doc['size']==list(RAW_SIZE)
                    and not doc['rgb_reference'] and doc['cameras']==RECIPE['camera_order']
                    and doc['scene']=='7458568461947999548_700_000_720_000'
                    and doc['checkpoint']=='77235fc9a48599c3686f8d3eb419332bf300a66df710a458d2080b4c21b3ca63',
                    'wrong native bank')
            times={r['raw']:r['front_s'] for r in doc['rows']}
            require(all(r['front_s']==times[r['raw']] for r in doc['rows'])
                    and np.all(np.abs(np.diff([times[i] for i in range(COUNT)])-.1)<.01),'timestamps')
        else:
            require(doc['route']=='qwen' and doc['native_manifest_sha256']==manifests['native']
                    and doc['checkpoint']==read(HOME/'native/manifest.json')['checkpoint']
                    and doc['scene']=='7458568461947999548_700_000_720_000' and doc['smoke_sha256']
                    and doc['canvas_wh']==list(RAW_SIZE) and doc['formal']['images']==594
                    and doc['formal']['forwards']==4752 and doc['formal']['optimizer_updates']==0
                    and not doc['recipe']['photo'] and doc['recipe']['steps']==8
                    and doc['recipe']['seed']==42,'wrong Qwen recipe or input')
        index=source_index(doc,folder)
        require(len({r['rgb_sha256'] for r in index.values()})==3*COUNT,('repeated RGB',folder))
        for (c,n),row in index.items():
            if folder=='qwen':
                original=data[c,n]['native']
                require(row['native_sha256']==original['sha256'],('wrong native',c,n))
                require(row['rgb_sha256']!=original['rgb_sha256'],('unprocessed',c,n))
            require(sha(row['path'])==row['sha256'],row['path'])
            data.setdefault((c,n),dict(camera=c,raw=n,front_s=times[n]))[folder]=row
        require(sha(manifest)==manifests[folder],'Manifest modified during indexing')
    return manifests,data


def pair(data,c,start):
    rows=[data[c,n] for n in range(start,start+LENGTH)]
    require([(r['camera'],r['raw']) for r in rows]==[(c,n) for n in range(start,start+LENGTH)],'pair order')
    return rows


def select(n):
    return 0 if n<CUT else 77


def hardware():
    def query(field):
        return subprocess.check_output(['nvidia-smi','--query-gpu='+field,'--format=csv,noheader,nounits'],
                                       text=True,timeout=20).strip()
    gpu=query('name,uuid,memory.total,driver_version')
    require('GPU-' in gpu and '\n' not in gpu,'single GPU required')
    return dict(boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),gpu=gpu)


def paths():
    require(subprocess.check_output(['findmnt','-no','FSTYPE','-T','/cloud/cloud-s3fs'],
                                    text=True,timeout=20).strip()=='fuse.s3fs','cloud mount missing')
    # This is a read-only local link to an existing SSD file, not a second model copy.
    # Resolve the original cloud artifact if this cache or hard-link support is unavailable.
    (SSD/'weights').mkdir(exist_ok=True,parents=True)
    out={}
    for name,(filename,expected) in CHECKPOINTS.items():
        original=REC/'weights'/filename
        local=SSD/'weights'/filename
        if not local.exists():
            try:
                candidate=CACHE/filename
                if candidate.is_file() and not candidate.is_symlink() and sha(candidate)==expected:
                    os.link(candidate,local)
            except OSError:
                pass
        path=local if local.is_file() and sha(local)==expected else original
        if path==original:
            require(sha(original)==expected,('cloud weight identity',original))
        out[name]=str(path)
    return out


def versions():
    import torch, torchvision
    from recamdriving.pipeline import PipelineConfig, ReCamDrivingPipeline
    from recamdriving.camera import build_lateral_camera_condition
    require(Path(sys.executable).absolute()==REC/'env/bin/python','ReCam interpreter required')
    require(torch.__version__=='2.7.1+cu126' and torchvision.__version__=='0.22.1+cu126','runtime')
    require(PipelineConfig().seed==0 and PipelineConfig().num_inference_steps==50,'inference config')
    vendor=SRC/'recamdriving'
    listing=''.join(f'{sha(p)}  ./{p.relative_to(vendor)}\n' for p in sorted(vendor.rglob('*.py')))
    require(hashlib.sha256(listing.encode()).hexdigest()==VENDOR_SHA,'ReCam vendor source changed')
    require(sys.modules['recamdriving.pipeline'].__file__==str(vendor/'pipeline.py'),'wrong package')
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        actual=build_lateral_camera_condition(0.,dtype=torch.bfloat16)
    expected=torch.eye(4,dtype=torch.bfloat16)[:3].reshape(1,12).expand(62,-1)
    require(torch.equal(actual,expected),'camera transform')
    return dict(torch=str(torch.__version__),torchvision=str(torchvision.__version__),PIL=PIL_VERSION,
                numpy=np.__version__,vendor_py_sha256=VENDOR_SHA,runner_sha256=sha(__file__),
                weights={k:v[1] for k,v in CHECKPOINTS.items()})


def tensor(rows, role):
    import torch
    from recamdriving.video import preprocess_frame
    from recamdriving.pipeline import ReCamDrivingPipeline
    require(role in ('qwen','native') and len(rows)==LENGTH,'tensor dimensions')
    # Preallocate the official layout to avoid retaining a second full stack.
    stack=torch.empty((1,3,LENGTH,480,832),dtype=torch.float32)
    for i,row in enumerate(rows):
        item=row[role]
        rgb=png(item['path'],item)
        t=preprocess_frame(canvas(rgb))
        require(tuple(t.shape)==(3,480,832) and torch.isfinite(t).all().item(),'tensor image')
        stack[0,:,i].copy_(t)
    ReCamDrivingPipeline._validate_video_tensor(stack)
    return stack


def metrics(a,b):
    d=(np.asarray(a,dtype=np.float32)-np.asarray(b,dtype=np.float32))/255.
    mse=float(np.square(d).mean(dtype=np.float64))
    return dict(mae=float(np.abs(d).mean(dtype=np.float64)),psnr_db=-10.*math.log10(max(1.e-10,mse)))



def verify(folder,binding,rows,replay=None,deep=False):
    result=read(folder/'complete.json')
    require(result['binding']==binding and result['replay_sha256']==replay,'window identity')
    require(len(rows)==LENGTH and len(result['frames'])==LENGTH,'window length')
    require(len(result['calls'])==binding['steps'] and result['reserved_bytes']>0,'step budget')
    require(result['cuda_s']==sum(result['calls']) and min(result['calls'])>0,'CUDA duration')
    require(sha(result['latents'])==result['latents_sha256'],'latent checkpoint')
    for native,f in zip(rows,result['frames']):
        require((f['raw'],f['camera'])==(native['raw'],native['camera']),'frame chronology')
        require(f['qwen_sha256']==native['qwen']['sha256'] and
                f['native_sha256']==native['native']['sha256'],'input provenance')
        require(f['window_start']==binding['start'] and f['rgb_sha256'] not in
                [native[r]['rgb_sha256'] for r in ('qwen','native')],'frame provenance')
        rgb=png(f['path'],f)
        if deep:
            for role in ('native','qwen'):
                ref=png(native[role]['path'],native[role])
                require(metrics(rgb,ref)==f['vs_'+role],'window metrics')
    require(len(set(f['rgb_sha256'] for f in result['frames']))==LENGTH,'duplicate decoded frame')
    return result


def infer(folder,binding,rows,restore):
    """Fresh CUDA worker, including for cold replay. One published window is the recovery unit."""
    import torch
    from recamdriving.pipeline import PipelineConfig, ReCamDrivingPipeline
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.set_num_threads(4)
    device=hardware()
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA bfloat16')
    require(key(rows)==binding['pair'] and sha(__file__)==binding['runner'],'worker binding')
    if 'device' in binding:
        require(device==binding['device'],'engineering device changed')
    weights=paths()
    attempt=folder/f'attempt_{time.time_ns()}'
    attempt.mkdir(parents=True)
    started=time.monotonic()
    calls=[]

    def progress(status):
        write(folder/'progress.json',dict(status=status,binding=binding,attempt=str(attempt),
                                          wall_s=time.monotonic()-started,calls=calls,
                                          peak_bytes=torch.cuda.max_memory_reserved()))

    progress('loading')
    model=ReCamDrivingPipeline.from_pretrained(weights['model'],vae_path=weights['vae'],device='cuda')
    forward=model.model.forward
    decode=model.vae.decode

    def observed(*args,**kw):
        start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            out=forward(*args,**kw)
        stop.record()
        require(torch.isfinite(out).all().item(),'non-finite denoiser output')
        stop.synchronize()
        calls.append(start.elapsed_time(stop)/1000.)
        progress('denoising')
        return out

    def checked_decode(*args,**kw):
        progress('decoding')
        out=decode(*args,**kw)
        require(torch.isfinite(out).all().item(),'non-finite VAE output')
        return out

    model.model.forward=observed
    model.vae.decode=checked_decode
    replay=None
    with torch.inference_mode():
        if restore:
            prev=verify(restore,binding,rows)
            replay=sha(restore/'complete.json')
            data=torch.load(prev['latents'],map_location='cpu',weights_only=True)
            require(data['binding']==binding,'checkpoint binding')
            source,condition=data['source'].cuda(),data['condition'].cuda()
        else:
            progress('encoding_qwen')
            source=model.encode_video(tensor(rows,'qwen'))
            progress('encoding_native')
            condition=model.encode_video(tensor(rows,'native'))
        for z in (source,condition):
            require(tuple(z.shape)==(1,16,31,60,104) and torch.isfinite(z).all().item(),'VAE latents')
        require(not torch.equal(source,condition),'dual inputs collapsed')
        path=attempt/'latents.pt'
        with path.open('xb') as handle:
            torch.save(dict(binding=binding,source=source.cpu(),condition=condition.cpu()),handle)
            handle.flush()
            os.fsync(handle.fileno())
        generated=model.generate_from_latents(source,condition,0.,
                  config=PipelineConfig(num_inference_steps=binding['steps'],seed=RECIPE['seed']))
    require(len(generated)==LENGTH and len(calls)==binding['steps'],'missing frames or steps')
    progress('evaluation')
    frames=[]
    for x,row in zip(generated,rows):
        n=row['raw']
        out=unpad(x.convert('RGB'))
        dest=attempt/f'{n:03d}.png'
        out.save(dest,format='PNG',compress_level=3)
        record=dict(raw=n,camera=row['camera'],path=str(dest),sha256=sha(dest),
                    rgb_sha256=hashlib.sha256(out.tobytes()).hexdigest(),window_start=binding['start'])
        for role in ('qwen','native'):
            item=row[role]
            record[role+'_sha256']=item['sha256']
            record['vs_'+role]=metrics(out,png(item['path'],item))
        frames.append(record)
    hashes=[f['rgb_sha256'] for f in frames]
    if replay:
        require(hashes==[f['rgb_sha256'] for f in prev['frames']],'cold replay pixel mismatch')
    result=dict(binding=binding,device=device,frames=frames,latents=str(path),
                latents_sha256=sha(path),calls=calls,cuda_s=sum(calls),wall_s=time.monotonic()-started,
                reserved_bytes=torch.cuda.max_memory_reserved(),replay_sha256=replay,optimizer_updates=0)
    write(attempt/'complete.json',result)
    verify(attempt,binding,rows,replay,deep=True)
    write(folder/'complete.json',result)
    progress('complete')


def overlap(camera,windows,data):
    """Compare corresponding observations across the two independently denoised contexts."""
    def window(start,n):
        f=windows[camera,start]['frames'][n-start]
        require((f['camera'],f['raw'])==(camera,n),'window image order')
        return png(f['path'],f)
    def frame(role,n):
        f=data[camera,n][role]
        return png(f['path'],f)
    rows=[]
    steps=[]
    prev={}
    for n in range(77,121):
        src={k:window(k,n) for k in STARTS}
        rows.append(dict(raw=n,**metrics(src[0],src[77])))
        if prev:
            a,b=select(n-1),select(n)
            steps.append(dict(raw=n,first_mae=metrics(prev[0],src[0])['mae'],
                              second_mae=metrics(prev[77],src[77])['mae'],
                              merged_mae=metrics(prev[a],src[b])['mae']))
        prev=src
    cut=next(t for t in steps if t['raw']==CUT)
    local=statistics.median(t['merged_mae'] for t in steps if 0<abs(t['raw']-CUT)<=10)
    seam=dict(from_raw=CUT-1,to_raw=CUT,cross_mae=cut['merged_mae'],
              first_mae=cut['first_mae'],second_mae=cut['second_mae'],
              native_mae=metrics(frame('native',CUT-1),frame('native',CUT))['mae'],
              qwen_mae=metrics(frame('qwen',CUT-1),frame('qwen',CUT))['mae'],
              local_median_mae=local,ratio_to_local=cut['merged_mae']/max(local,1.e-8))
    return dict(camera=camera,rows=rows,adjacent=steps,seam=seam,
                mean_mae=statistics.mean(r['mae'] for r in rows),
                mean_psnr_db=statistics.mean(r['psnr_db'] for r in rows))


def merge(root, windows, data, plan, gate):
    summary=dict(recipe=RECIPE,plan_sha256=key(plan),cameras=[overlap(c,windows,data) for c in CAMERAS])
    require(all(len(s['rows'])==44 for s in summary['cameras']),'overlap')
    write(FINAL/'overlap.json',summary)
    output=[]
    for n in range(COUNT):
        for c in CAMERAS:
            start=select(n)
            item=windows[c,start]['frames'][n-start]
            require(item['raw']==n and item['camera']==c and item['window_start']==start,'cut')
            dest=FINAL/sensor_frame(c,n)
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists() or sha(dest)!=item['sha256']:
                temp=dest.with_suffix('.tmp')
                shutil.copyfile(item['path'],temp)
                require(sha(temp)==item['sha256'],'copy integrity')
                os.replace(temp,dest)
            png(dest,item)
            output.append(dict(item,path=str(dest),front_s=data[c,n]['front_s']))
    require(len(set(r['rgb_sha256'] for r in output))==594,'output uniqueness')
    for role,h in plan['manifests'].items():
        require(sha(HOME/role/'manifest.json')==h,'upstream changed during inference')
    for w in windows.values():
        require(w['binding']['phase']=='formal' and len(w['calls'])==50,'formal only')
    done=dict(route='qwen_recam',scene=plan['scene'],size=list(RAW_SIZE),views=len(output),
              times=COUNT,recipe=RECIPE,plan=plan,plan_sha256=key(plan),rows=output,
              native_manifest_sha256=plan['manifests']['native'],qwen_manifest_sha256=plan['manifests']['qwen'],
              formal_cuda_s=sum(w['cuda_s'] for w in windows.values()),formal_steps=300,
              overlap_sha256=sha(FINAL/'overlap.json'),windows_sha256=[key(w) for w in windows.values()],
              smoke=gate,smoke_sha256=key(gate),run=str(root))
    write(root/'manifest.json',done)
    write(FINAL/'manifest.json',done)
    print('ReCam merged',len(output),sha(FINAL/'manifest.json'),flush=True)



def check():
    """Preflight independent of the native and Qwen jobs, with a stack of 121 unique CPU fixtures."""
    import torch
    import tempfile
    from recamdriving.video import preprocess_frame
    torch.set_num_threads(2)
    env=versions()
    weights=paths()
    qc=read(HOME/'native_check.json')
    require(qc['verified'] and qc['source']=='dense_40k' and qc['size']==list(RAW_SIZE) and
            qc['views']==594 and qc['times']==198 and qc['cameras']==RECIPE['camera_order'],'native contract')
    index={(c,n):dict(camera=c,raw=n) for n in range(COUNT) for c in CAMERAS}
    for c in CAMERAS:
        a,b=[pair(index,c,s) for s in STARTS]
        require(a[77:]==b[:44],'overlap mapping')
        require([pair(index,c,select(n))[n-select(n)] for n in range(COUNT)]==
                [index[c,n] for n in range(COUNT)],'window merge')
    bad=dict(rows=[dict(raw=0,camera=0,path='0/000.png',sha256='x',rgb_sha256='y')]*594)
    try:
        source_index(bad,'native')
    except RuntimeError as e:
        require('duplicate observation' in str(e),'unexpected index error')
    else:
        raise RuntimeError('duplicate acceptance')
    panel=HOME.parent/'hires/output/dense/four_090_0.png'
    require(sha(panel)==read(panel.parent/'ready.json')['files'][panel.name],'fixture source')
    with Image.open(panel) as sample:
        rgb=sample.crop((960,0,1920,640))
    a=canvas(rgb)
    small=rgb.resize((720,480),Image.Resampling.LANCZOS)
    p=np.asarray(a)
    require(a.size==PADDED_SIZE and np.array_equal(p[:,56:-56],np.asarray(small))
            and np.array_equal(p[:,:56],p[:,57:113][:,::-1])
            and np.array_equal(p[:,-56:],p[:,719:775][:,::-1]),'reflection')
    require(unpad(a).tobytes()==small.resize(RAW_SIZE,Image.Resampling.LANCZOS).tobytes(),'inverse')
    require(torch.equal(preprocess_frame(a),torch.from_numpy(p.copy()).permute(2,0,1).float()
                        .div_(255.).mul_(2.).sub_(1.)),'preprocessor changed canvas')
    with tempfile.TemporaryDirectory(prefix='recam_cpu_',dir=SSD) as tmp:
        rows=[]
        for n in range(LENGTH):
            path=Path(tmp)/f'{n:03d}.png'
            img=Image.new('RGB',RAW_SIZE,(n,10,100))
            img.save(path,compress_level=1)
            item=dict(path=str(path),sha256=sha(path),rgb_sha256=hashlib.sha256(img.tobytes()).hexdigest())
            rows.append(dict(raw=n,camera=0,native=item))
        stack=tensor(rows,'native')
        test=torch.arange(LENGTH,dtype=torch.float32).div_(255.).mul_(2.).sub_(1.)
        require(torch.equal(stack[0,0,:,100,100],test),'stack order or value')
        require(torch.isfinite(stack).all().item(),'invalid stack')
        del stack
    require(not torch.cuda.is_initialized(),'unexpected CUDA context')
    report=dict(recipe=RECIPE,identity=env,weight_locations=weights,
                native_contract_sha256=sha(HOME/'native_check.json'),dense_fixture_sha256=sha(panel),
                synthetic_stack=[1,3,121,480,832],real_view_roundtrip=True,identity_camera_count=62,
                tested_index=594,overlap_per_camera=44,rejected_duplicate=True,
                gpu_calls=0,model_loaded=False,real_pairs_tested=False,verified=True)
    write(HOME/'recam_check.json',report)
    print('ReCam CPU preflight',sha(HOME/'recam_check.json'),flush=True)


def execute(stage):
    identity=versions()
    paths()
    check_report=read(HOME/'recam_check.json')
    require(check_report['verified'] and check_report['recipe']==RECIPE and
            check_report['identity']==identity,'rerun check for this version')
    device=hardware()
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                text=True,timeout=20).strip(),'GPU slot occupied')
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                                     text=True,timeout=20).strip())
    require(free>=20000,'GPU memory')
    require(shutil.disk_usage(HOME).free>=4*1024**3,'insufficient SSD')
    manifests,data=inputs()
    plan=dict(scene=read(HOME/'native/manifest.json')['scene'],manifests=manifests,recipe=RECIPE,
              identity=identity,window_inputs=[key(pair(data,c,s)) for c in CAMERAS for s in STARTS])
    root=SSD/key(plan)
    write(root/'plan.json',plan)
    smoke=root/'smoke'/key(device)
    write(SSD/'active.json',dict(root=str(root),stage=stage,smoke=str(smoke),device=device))

    def window(label,c,start,steps,restore=None,formal=False):
        rows=pair(data,c,start)
        binding=dict(plan=key(plan),runner=identity['runner_sha256'],phase='formal' if formal else 'engineering',
                     steps=steps,camera=c,start=start,pair=key(rows))
        if not formal:
            binding['device']=device
        folder=(root/'formal' if formal else smoke)/label
        replay=sha(restore/'complete.json') if restore else None
        saved=folder/'complete.json'
        write(SSD/'progress.json',dict(group=binding['phase'],window=label,folder=str(folder),steps=steps,
                                       status='checking' if saved.exists() else 'inference'))
        if saved.is_file():
            result=verify(folder,binding,rows,replay)
        else:
            require(stage=='smoke' or formal,'Run smoke on these inputs and this GPU first')
            proc=mp.get_context('spawn').Process(target=infer,args=(folder,binding,rows,restore))
            proc.start()
            proc.join()
            require(proc.exitcode==0,('worker failed',str(folder),proc.exitcode))
            result=verify(folder,binding,rows,replay)
        print('verified',label,steps,round(result['cuda_s'],2),result['reserved_bytes'],flush=True)
        return result

    first=window('start',0,0,12)
    replay=window('cold',0,0,12,smoke/'start')
    require([x['rgb_sha256'] for x in first['frames']]==[x['rgb_sha256'] for x in replay['frames']],
            'cold replay pixels')
    trials=[first,replay]
    while sum(x['cuda_s'] for x in trials)<600.:
        remaining=600.-sum(x['cuda_s'] for x in trials)
        count=min(12,max(1,math.ceil(remaining/statistics.median(first['calls']))))
        trials.append(window(f'extra_{len(trials):02d}',0,0,count))
    trials.append(window('next',0,77,1))
    gate=dict(plan=key(plan),device=device,cuda_s=sum(x['cuda_s'] for x in trials),
              steps=sum(len(x['calls']) for x in trials),next_window=True,identical_replay=121,
              replay='fresh process + full-window denoising from saved source/condition latents',
              window_sha256=[key(x) for x in trials],verified=True)
    if stage=='smoke':
        write(smoke/'smoke.json',gate)
        write(SSD/'smoke.json',gate)
        print('ReCam GPU smoke',gate,flush=True)
        return
    require(read(smoke/'smoke.json')==gate,'smoke mismatched')
    prior=FINAL/'manifest.json'
    if prior.exists():
        require(read(prior)['plan_sha256']==key(plan),'existing release belongs to a different run')
    results={(c,s):window(f'{c}_{s:03d}',c,s,50,formal=True) for c in CAMERAS for s in STARTS}
    merge(root,results,data,plan,gate)
    write(SSD/'progress.json',dict(status='complete',manifest_sha256=sha(prior),rows=594))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=['check','smoke','formal'])
    arg=cli.parse_args()
    SSD.mkdir(parents=True,exist_ok=True)
    with (SSD/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if arg.stage=='check':
            check()
        else:
            execute(arg.stage)
