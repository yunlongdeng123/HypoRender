#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Physical 960x640 RGB on all 199x3 cameras, from frozen historical SH models.

./render_hist597.py --check
./render_hist597.py U10 --check --blackcar
EXPECTED_BOOT=$(cat /proc/sys/kernel/random/boot_id) CUDA_VISIBLE_DEVICES=0 ./render_hist597.py U10 --gpu --blackcar
./render_hist597.py U10 --verify

For new full-training models, the caller holds the GPU lock, torch.no_grad() and
the phase barrier during render_all(...). The optional per_view(b,actors,cam,row,
pkg,rgb) receives a physical camera, merged render packet and read-only uint8 HWC
RGB and may return a small JSON dictionary. Its owner calls finish() separately.
"""
import argparse,hashlib,importlib.util,json,os,re,shutil,sys,tempfile
from pathlib import Path
if not __debug__:
    raise RuntimeError('Assertions required')
if __name__=='__main__':
    if '--gpu' not in sys.argv:
        os.environ['CUDA_VISIBLE_DEVICES']=''
    for x in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[x]='1'
    if os.nice(0)<19:
        os.nice(19-os.nice(0))
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    sys.dont_write_bytecode=True
import numpy as np,cv2
if __name__=='__main__':
    cv2.setNumThreads(1)
SRC=Path(__file__).resolve()
HERE=SRC.parent
R=HERE.parent
W=Path('/root/autodl-tmp/_wsjob')
WORK=W/HERE.name
SLOT=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
H=R/'s1_h35_20261227'
COORD=W/H.name/'coord'
VIEWS=COORD/'scene/views.json'
TAIL=R/'s1_vehicle_policy_20261230/benchmark/tail25.py'
DENSE=R/'s1_blackcar_20261230/dense.py'
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
ALL=[(i,c) for i in range(199) for c in CAMS]
HELD=[k for k in ALL if k[0]%5==4]
TAGS=('U10','V10','U15','U20','U25')
PINS={
    TAIL:'82b50912cf8bec641ff8daa0869d99568d263c05233b0d3a7eec9d7b738dd340',
    VIEWS:'e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b',
    H/'scale_z/views/capture.py':'8e2025823e2b6b05773c505004296cb21f9bb8585804f76c9d5ecb3e8a28ff04',
    H/'scale_z/views/bindings.py':'333d7c2627e55ca577ff3ac557a9f7cad0938451dc37e5d2b287ebebb4c6d51b',
    R/'s1_d_hires_20261227/native_eval.py':'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda'}
TEN={'U10':'9bce45f938b52091fd30a36a50a25fd466ddebe3661a47ac8f3e8e24b5e0a19a',
     'V10':'732c6adcbac82e67597f94bf704fcf4645b02c45204803c4f93eebe77dbed69e'}
def read(p):
    return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()
def digest(buf):
    return hashlib.sha256(buf).hexdigest()
def mod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    v=importlib.util.module_from_spec(spec)
    sys.modules[name]=v
    spec.loader.exec_module(v)
    return v
def name(k):
    return f'{k[0]:03}_{k[1]}.png'
def publish(p,data):
    assert not p.is_symlink()
    if p.exists():
        assert p.read_bytes()==data,('Preserve prior output',p)
        return
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix='.hist-') as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
        os.link(fp.name,p)
    assert sha(p)==digest(data)
def png(rgb):
    assert rgb.shape==(640,960,3) and rgb.dtype==np.uint8
    ok,blob=cv2.imencode('.png',rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
    assert ok
    return blob.tobytes()
def image(p,pin):
    if p.is_symlink():
        assert p.is_relative_to(W/H.name/'scale_z')
        assert p.readlink()==Path('/cloud/cloud-s3fs/HypoRender-065-20261219/ssd-tier/20261229_cold50')/pin[0]/(pin+'.png')
    else:
        assert p.resolve()==p
    data=p.read_bytes()
    assert digest(data)==pin and data.startswith(b'\x89PNG\r\n\x1a\n'),p
    bgr=cv2.imdecode(np.frombuffer(data,np.uint8),-1)
    assert bgr.shape==(640,960,3) and bgr.dtype==np.uint8
    return np.ascontiguousarray(bgr[:,:,::-1])
def space(extra=0):
    for p in (Path('/'),HERE,WORK):
        assert p.resolve()==p and p.is_dir() and shutil.disk_usage(p).free>10_000_000_000+extra,p
def at(rows):
    r=rows if isinstance(rows,dict) else {(v['raw'],v['camera']):v for v in rows}
    assert len(rows)==597 and set(r)==set(ALL)
    return r
def geometry(rows,meta):
    vp=Path(meta['views_path'])
    assert vp.is_relative_to(W) and sha(vp)==meta['views_sha'] and sha(VIEWS)==PINS[VIEWS]
    old,declared=at(read(VIEWS)),at(read(vp))
    table=at(rows)
    for key in ALL:
        a=table[key]
        assert key==(a['raw'],a['camera'])
        for k in ('K','T_source_world_from_camera','model_timestamp','timestamp_s'):
            assert a[k]==declared[key][k]
            np.testing.assert_allclose(a[k],old[key][k],rtol=0,atol=1.e-8)
    transform=Path(meta['runtime'])/'inputs/transform_matrix.txt'
    assert transform.is_relative_to(W)
    T=np.loadtxt(transform)
    np.testing.assert_allclose(T,np.loadtxt(COORD/'D/runtime/inputs/transform_matrix.txt'),rtol=0,atol=1.e-8)
    assert (meta['training_views'],meta['training_split']) in [(480,'historical_480'),(597,'all_597')]
    return table,T
def replay(rgb,key,ref):
    root,m=ref
    file=name(key)
    pin=m['files'][file]['native']
    old=image(root/file,pin)
    err=cv2.absdiff(rgb,old)
    item=dict(sha256=pin,max=int(err.max()),mae=float(err.mean()),changed_pixels=int((err!=0).any(-1).sum()))
    assert item['max']<=1 and item['mae']<.0001,(key,item)
    return item
def reference(meta):
    if meta['training_views']==597:
        return None
    p=Path(meta['historical_manifest'])
    assert p.is_relative_to(W) and sha(p)==meta['source_manifest']
    old=read(p)
    assert old['checkpoint']==meta['checkpoint'] and old['step']==meta['step']
    assert old['status']=='PASS' and old['views']==117 and old['optimizer_updates']==0
    assert set(old['files'])=={name(k) for k in HELD}
    return p.parent,old
def row_base(row,index):
    K=np.diag([2.,2.,1.])@np.asarray(row['K'])
    return dict(raw=row['raw'],camera=row['camera'],K=K.tolist(),image_index=index,legacy_front=False,
        physical=True,model_timestamp=row['model_timestamp'],timestamp_s=row['timestamp_s'])
def summary(items):
    matched=[v['replay'] for v in items.values() if 'replay' in v]
    if not matched:
        return dict(views=0)
    assert len(matched)==117
    return dict(views=117,max=max(q['max'] for q in matched),worst_mae=max(q['mae'] for q in matched),
        mean_mae=float(np.mean([q['mae'] for q in matched])),changed_pixels=sum(q['changed_pixels'] for q in matched))
def verify(output,meta,rec=None):
    record=read(output/'manifest.json') if rec is None else rec
    assert all(record[k]==v for k,v in meta.items()),'Different source metadata'
    assert record['status']=='PASS' and record['script']==sha(SRC) and record['views']==597
    assert record['physical'] and not record['legacy_front'] and record['optimizer_updates']==0
    assert record['resolution']==[960,640] and not record['calibrated']
    rows,_=geometry(read(meta['views_path']),meta)
    ref=reference(meta)
    files=record['files']
    expected={name(k) for k in ALL}
    assert set(files)=={p.name for p in output.glob('*_CAM_FRONT*.png')}==expected
    pixels=set()
    for index,k in enumerate(ALL):
        p=output/name(k)
        v=files[p.name]
        assert all(v[s]==field for s,field in row_base(rows[k],index).items()) and v['native_path']==str(p)
        rgb=image(p,v['native'])
        assert digest(rgb.tobytes())==v['rgb']
        pixels.add(v['rgb'])
        if ref and k in HELD:
            assert replay(rgb,k,ref)==v['replay']
        else:
            assert 'replay' not in v
    assert len(pixels)==597 and record['replay']==summary(files)
    return record

def render_all(b,actors,capture,rows,tag,output,metadata,per_view=None):
    """Requires the caller's exclusive task slot, phase barrier and torch.no_grad()."""
    import torch
    from pair_render import settings
    assert not torch.is_grad_enabled() and torch.cuda.is_initialized()
    assert not b.args.neg_fov and b.handoff is None and b.shadow_enabled and b.bank.enabled_residual
    assert list(actors)==list(b.args.dynamic_actor_ids)
    assert re.fullmatch('[A-Za-z0-9_-]+',tag)
    meta=json.loads(json.dumps(metadata,default=os.fspath,allow_nan=False))
    assert all(k in meta for k in ('runtime','views_path','views_sha','step','checkpoint','checkpoint_path','training_views','training_split'))
    assert b.step==meta['step'] and meta.get('optimizer_updates',0)==0
    assert meta.get('legacy_front',False) is False and meta.get('physical',True) is True
    assert not meta.get('calibrated',False) and not meta.get('corrected',False)
    output=Path(output).absolute()
    assert output.is_relative_to(WORK) and output!=WORK and output.resolve()==output
    ck=Path(meta['checkpoint_path'])
    assert ck.is_relative_to(W) and sha(ck)==meta['checkpoint']
    rows,T=geometry(rows,meta)
    ref=reference(meta)
    base=dict(meta,tag=tag,script=sha(SRC),status='PASS',views=597,optimizer_updates=0,physical=True,
        resolution=[960,640],cameras=list(CAMS),legacy_front=False,calibrated=False,corrected=False,
        static_points=len(b.static._xyz),dynamic_points=len(b.dynamic._xyz))
    if ref:
        assert all(base[k]==ref[1][k] for k in ('static_points','dynamic_points'))
    mp=output/'manifest.json'
    existing=verify(output,base) if mp.is_file() else None
    if existing and per_view is None:
        return existing
    space(1_400_000_000)
    output.mkdir(exist_ok=True,parents=True)
    assert output.resolve()==output
    controls=[b.dynamic._xyz,b.dynamic._opacity,b.dynamic._scaling,b.dynamic._actor_id,
              b.static._xyz,b.static._opacity,b.static._scaling,b.bank.residual,b.shadow.strength]
    versions=[a._version for a in controls]
    grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
        torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
    files={}
    for index,key in enumerate(ALL):
        raw,c=key
        row=rows[key]
        p=output/name(key)
        low=b.scene.get_physical(raw,c)
        cam=capture.n.hi_camera(low,grid,row)
        assert (cam.image_width,cam.image_height)==(960,640) and not cam.legacy_front
        assert (cam.raw,cam.camera_name)==key and abs(row['model_timestamp']-cam.timestamp)<1.e-7
        np.testing.assert_allclose(cam.camera_center.cpu().numpy(),
             (T@np.asarray(row['T_source_world_from_camera']))[:3,3],atol=2.e-5,rtol=0.)
        cfg=settings(cam,b.args,b.static.active_sh_degree)
        np.testing.assert_array_equal(np.float32([cfg.tanfovx,cfg.tanfovy]),np.float32([480/cam.fx,320/cam.fy]))
        pkg=b.render(cam,aux=per_view is not None or key in capture.e.c.ROAD)
        rgb=capture.n.to8(capture.e.c.image(pkg)[0])
        rgb.setflags(write=False)
        entry=row_base(row,index)
        blob=png(rgb)
        entry.update(native=digest(blob),native_path=str(p),rgb=digest(rgb.tobytes()))
        if ref and key in HELD:
            entry['replay']=replay(rgb,key,ref)
        if per_view is not None:
            detail=per_view(b,actors,cam,row,pkg,rgb)
            if detail is not None:
                assert isinstance(detail,dict)
                json.dumps(detail,allow_nan=False)
                entry['extra']=detail
            assert entry['rgb']==digest(rgb.tobytes())
        del pkg
        publish(p,blob)
        files[p.name]=entry
        if len(files)%30==0 or len(files)==597:
            space(250_000_000)
            print('PROGRESS',tag,len(files),shutil.disk_usage(WORK).free,flush=True)
    torch.cuda.synchronize()
    assert b.step==meta['step'] and versions==[a._version for a in controls]
    assert [len(b.static._xyz),len(b.dynamic._xyz)]==[base['static_points'],base['dynamic_points']]
    assert sha(ck)==meta['checkpoint']
    record=dict(base,files=files,replay=summary(files))
    verify(output,meta,record)
    if existing:
        assert all(existing['files'][k]['native']==v['native'] for k,v in files.items())
        return existing
    publish(mp,(json.dumps(record,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode())
    print('PASS',tag,mp,sha(mp),record['replay'],flush=True)
    return record

def paths(tag):
    assert tag in TAGS
    step=int(tag[1:])*1000
    job=W/('s1_vehicle_b6_20261229' if tag[0]=='U' else 's1_vehicle_guarded_20261230')
    folder=job/'scale_z'/str(step)
    return step,job,folder,job/'score'/tag,folder/'run'/f'complete_{step:06}.pt'
def bind():
    assert all(sha(p)==h for p,h in PINS.items())
    tail=mod('hist597_idle',TAIL)
    assert tail.SLOT==SLOT and SLOT.is_file()
    sys.path.insert(0,str(H/'scale_z/views'))
    import capture as cap
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    assert Path(cap.__file__)==H/'scale_z/views/capture.py' and Path(cap.n.__file__)==R/'s1_d_hires_20261227/native_eval.py'
    assert cap.e.LOCK==SLOT and cap.z.CAM==CAMS and cap.z.VIEWS==VIEWS
    assert all(sha(p)==v for p,v in tail.PINS.items())
    cap.z.inspect_runtime()
    return cap,tail,torch

def evidence(cap,tag,fixture=False):
    step,job,folder,score,ck=paths(tag)
    if fixture:
        job=W/H.name
        folder=job/'scale_z'/str(step)
        score=folder/'eval'
        ck=folder/'run'/ck.name
    rp=folder/'receipt.json'
    fp=score/'manifest.json'
    cert=read(ck.with_suffix('.pt.json'))
    if fixture and ck.is_symlink():
        expected=Path('/cloud/cloud-s3fs/HypoRender-065-20261219/_wsjob')/job.name/'states'/cert['sha256']/ck.relative_to(job)
        assert ck.resolve()==expected
    else:
        assert ck.resolve()==ck
    assert ck.stat().st_size==cert['bytes']
    assert (cert['status'],cert['method'],cert['step'])==('COMPLETE_STATE_SAVED','SH',step)
    m=read(rp)
    assert (m['status'],m['kind'],m['mode'])==('Z_TRAIN_COMPLETE','formal','low' if step==10000 else 'high')
    assert (m['first'],m['last'],m['updates'])==(step-4999,step,5000)
    assert m['counters']['optimizer_updates']==step and not m['counters']['smoke'] and m['finished']
    assert m['checkpoint']==str(ck) and m['sha256']==cert['sha256']==m['states'][str(step)]
    assert m['evaluation']==sha(fp) and m['child_record']==sha(folder/'run/verified_z.json')
    assert m['log']==sha(folder/'run/steps.jsonl') and m['proof']==sha(folder/'run/finished.json')
    assert all(m[k]==v for k,v in read(folder/'run/verified_z.json').items())
    if not fixture:
        assert all(m[k]==v for k,v in read(folder/'stage.json').items())
        assert m['gate']==sha(m['gate_path']) and m['controller']==sha(R/job.name/'extend/driver.py')
        if tag in TEN:
            assert m['sha256']==TEN[tag]
        else:
            assert read(job/'scale_z'/str(step-5000)/'receipt.json')['sha256']==m['parent']
    hist=cap.z.verify(score,str(step),full=False)
    assert hist['checkpoint_path']==str(ck) and hist['checkpoint']==m['sha256'] and hist['step']==step
    assert hist['formal'] and hist['views']==117 and hist['cameras']==list(CAMS)
    return dict(step=step,checkpoint=m['sha256'],checkpoint_path=str(ck),receipt=sha(rp),
        historical_manifest=str(fp),source_manifest=sha(fp),training_views=480,training_split='historical_480',
        runtime=str(cap.z.R),views_path=str(VIEWS),views_sha=hist['views_sha'],physical=True,legacy_front=False,
        optimizer_updates=0,source=hist['source'],binding=hist['binding'],plan=hist['plan'],tag=tag)

def check(cap,torch,tags,blackcar):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    import inspect
    if blackcar:
        dense=mod('hist_dense_a3',DENSE)
        inspect.signature(dense.Dense).bind('U10',{})
        inspect.signature(dense.Dense.__call__).bind(*([None]*7))
        inspect.signature(dense.Dense.finish).bind(None)
        print('HOOK_OK',DENSE,sha(DENSE))
    for tag in tags:
        step,job,folder,score,ck=paths(tag)
        fixture=not (folder/'receipt.json').is_file()
        meta=evidence(cap,tag,fixture)
        ref=reference(meta)
        rows,T=geometry(read(VIEWS),meta)
        assert T.shape==(4,4)
        grid=np.zeros((640,960,2),'f')
        from types import SimpleNamespace
        for index,k in enumerate(ALL):
            row=rows[k]
            entry=row_base(row,index)
            K=row['K']
            cam=SimpleNamespace(image_width=480,image_height=320,legacy_front=False,raw=k[0],camera_name=k[1],
                fx=K[0][0],fy=K[1][1],cx=K[0][2],cy=K[1][2],timestamp=row['model_timestamp'],full_proj_transform=None)
            hi=cap.n.hi_camera(cam,grid,row)
            assert [hi.fx,hi.fy]==[entry['K'][0][0],entry['K'][1][1]]
            assert hi.timestamp==entry['model_timestamp'] and not hi.legacy_front
        matches=[]
        tested=HELD[:3] if fixture else HELD
        for k in HELD:
            p=ref[0]/name(k)
            pin=ref[1]['files'][p.name]['native']
            if k not in tested:
                assert p.is_symlink() and p.readlink().name==pin+'.png' or p.is_file()
                continue
            rgb=image(p,pin)
            if k==HELD[0]:
                assert np.array_equal(cap.n.to8(rgb.astype('f')/255),rgb)
                assert digest(png(rgb))==ref[1]['files'][p.name]['native']
            matches.append(replay(rgb,k,ref))
        assert len(matches)==len(tested) and all(v['max']==0 for v in matches)
        print('CPU_ROUTE_PASS',tag,json.dumps(dict(formal_receipt=not fixture,fixture=fixture,
                reference='Z'+str(step//1000) if fixture else tag,checkpoint_path=str(ck),
                verified_replay_inputs=len(tested),manifest_views=117,cameras=597,output=str(WORK/tag),cuda=False,writes=0)),flush=True)
    assert not torch.cuda.is_initialized()

def gpu(cap,tail,torch,tag,blackcar):
    meta=evidence(cap,tag)
    out=WORK/tag
    step,job,folder,score,ck=paths(tag)
    assert not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert os.environ.get('EXPECTED_BOOT')==cap.f.boot()
    assert 'H35_LOCK' not in os.environ and 'Z_SCALE_LOCK' not in os.environ
    if not blackcar and (out/'manifest.json').is_file():
        assert cap.f.verify(ck,step)['sha256']==meta['checkpoint']
        verify(out,meta)
        print('ALREADY_PASS',tag,sha(out/'manifest.json'))
        return
    with cap.e.slot():
        space(1_700_000_000)
        assert cap.f.verify(ck,step)['sha256']==meta['checkpoint']
        assert meta==evidence(cap,tag)
        assert not torch.cuda.is_initialized()
        idle=tail.idle()
        print('IDLE',idle,flush=True)
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        hook=mod('hist_dense_a3',DENSE).Dense(tag,meta) if blackcar else None
        with tempfile.TemporaryDirectory(prefix='.hist-'+tag+'-',dir=WORK) as tmp:
            scratch=Path(tmp)
            b,actors,phase=cap.restore(ck,step,scratch)
            with torch.no_grad(),phase(True,'coordinate_physical_export'):
                result=render_all(b,actors,cap,read(VIEWS),tag,out,meta,per_view=hook)
                if hook is not None:
                    print('BLACKCAR',tag,hook.finish(),flush=True)
            assert not list(scratch.rglob('*.pt'))
        assert meta==evidence(cap,tag)
        cap.z.inspect_runtime()
        space()
        print('DONE',tag,result['replay'],sha(out/'manifest.json'),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag',nargs='?',choices=TAGS)
    p.add_argument('--blackcar',action='store_true')
    group=p.add_mutually_exclusive_group(required=True)
    for k in ('check','verify','gpu'):
        group.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    if not a.tag and not a.check:
        p.error('--gpu and --verify require an explicit tag')
    if a.verify and a.blackcar:
        p.error('--verify validates native RGB. Black-car outputs use their own receipt.')
    print('FREE',[(str(p),shutil.disk_usage(p).free) for p in (Path('/'),HERE,WORK)],flush=True)
    space()
    cap,tail,torch=bind()
    if a.check:
        check(cap,torch,(a.tag,) if a.tag else TAGS,a.blackcar)
    elif a.verify:
        meta=evidence(cap,a.tag)
        assert cap.f.verify(Path(meta['checkpoint_path']),meta['step'])['sha256']==meta['checkpoint']
        v=verify(WORK/a.tag,meta)
        assert not torch.cuda.is_initialized()
        print('VERIFIED',a.tag,v['replay'],sha(WORK/a.tag/'manifest.json'))
    else:
        gpu(cap,tail,torch,a.tag,a.blackcar)
if __name__=='__main__':
    main()

