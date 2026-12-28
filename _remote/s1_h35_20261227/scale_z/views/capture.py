"""Cold, read-only SH capture for the world-Z runtime. No training or color fitting.
python -Bu scale_z/views/capture.py --tag Z10 --checkpoint /path/complete_010000.pt --out /path/Z10
python -Bu scale_z/views/capture.py --check
python -Bu scale_z/views/capture.py --tag Z10 --out /path/Z10 --verify
"""
import argparse,types,shutil,time,math
from concurrent.futures import ThreadPoolExecutor
import bindings as z
from bindings import os,sys,Path,read,sha,save
sys.path[:0]=[str(z.B6),str(z.B9/'init_eval')]
import fixed as f
import numpy as np,cv2
cv2.setNumThreads(1)
u=z.mod('worldz_body_probes',z.B9/'init_eval/capture.py')
e=u.e
n=e.n
assert list(n.cap.HELD)==z.HELD and list(n.SAMPLE)==z.SAMPLE
assert tuple(f.CAMS)==z.CAM and e.c.H15==z.H15
assert set(e.packets('20000'))==set(z.rays)
def sources():
    z.inspect_runtime()
    old=n.cap.views()
    current={(v['raw'],v['camera']):v for v in read(z.VIEWS)}
    assert set(current)==set(old) and len(current)==597
    delta=read(z.OFFSET)['dz_m']
    for key,row in current.items():
        v=old[key]
        for name in ('raw','camera','image','sha256','K','instance','semantic','input_sha256','model_timestamp','valid'):
            assert row[name]==v[name],(key,name)
        mat=np.array(v['T_source_world_from_camera'])
        mat[2,3]+=delta[row['raw']]
        np.testing.assert_allclose(row['T_source_world_from_camera'],mat,atol=1.e-10,rtol=0.)
    calibrate,prepare=e.c.color_functions()
    params=prepare(f.G,z.H15)
    return current,calibrate,params
def restore(checkpoint,step,out):
    # Keep barriers, recomputed transforms and the road-init receipt outside the frozen runtime.
    sys.path.insert(0,str(z.R/'code'))
    phase=types.ModuleType('phase_barrier')
    phase.__file__=str(z.R/'code/phase_barrier.py')
    source=Path(phase.__file__).read_text()
    assert source.count("DIR=ROOT/'coordination'")==1
    phase.LOCAL=out/'coordination'
    exec(compile(source.replace("DIR=ROOT/'coordination'","DIR=LOCAL"),phase.__file__,'exec'),vars(phase))
    sys.modules['phase_barrier']=phase
    f.R=e.R=z.R
    b,actors,guard=e.restore(checkpoint,step,out)
    assert guard is phase.phase and b.shadow_enabled and b.step==step
    assert hasattr(b.bank,'_frame_delta') and tuple(b.bank._frame_delta.shape)==(199,3)
    np.testing.assert_array_equal(b.bank._frame_delta.cpu().numpy(),np.array(read(z.OFFSET)['delta_model'],dtype='f'))
    return b,actors,guard
def delete_check(b,cam,out):
    x=b.render(cam,aux=False)['render']
    delete=b.render(cam,aux=False,delete=10)
    from common import ACTORS
    assert not delete['feature'][5+ACTORS.index(10)].count_nonzero()
    y=delete['render']
    delta=float((x-y).abs().mean())
    layers,full=b.contributions(cam)
    err=float((sum(layers.values())-full).abs().mean())
    assert math.isfinite(delta) and delta>0 and math.isfinite(err) and err<1.e-4
    key=out/'delete_a9_119_CAM_FRONT_480.png'
    img=n.to8(y.permute(1,2,0).cpu().numpy())
    assert img.shape==(320,480,3)
    assert cv2.imwrite(str(key),img[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
    assert np.array_equal(cv2.imread(str(key),1)[:,:,::-1],img)
    return dict(delete_a9_480=delta,composition_mae_480=err,delete_a9_render=sha(key))
def finish(out,row,frame,dep,calibrate,params,step):
    i,c=row['raw'],row['camera']
    stem=f'{i:03}_{c}';file=stem+'.png'
    rgb=n.to8(frame[0])
    gt,valid=n.gt_for(row)
    mse=np.square(rgb[valid].astype('d')-gt[valid]).mean()
    psnr=-10*math.log10(float(mse)/255**2)
    assert math.isfinite(psnr)
    raw=e.png(out/file,rgb)
    corrected=e.png(out/'corrected'/file,calibrate(row,*frame,*params))
    base=dict(raw=i,camera=c,model_timestamp=row['model_timestamp'],native=raw,native_path=str(out/file),corrected=corrected)
    view=dict(raw=i,camera=c,psnr=psnr,file=file,sha=raw,corrected=corrected)
    delete=None
    if dep is not None:
        maps,removed=dep
        maps['delete_rgb']=calibrate(row,*removed,*params)
        dest=out/'depth'/(stem+'.npz')
        e.c.archive(dest,maps)
        delete=sha(dest)
        save(dest.with_suffix('.json'),dict(stem=stem,camera=c,sha256=delete,step=step,shape=[640,960],
            delete_a3_max=0,time=row['model_timestamp']))
    return file,view,base,delete

def collect(tag,path,out):
    import torch
    t0=time.monotonic()
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    meta=read(path.with_suffix('.pt.json'))
    step=meta['step'];formal=step in z.FORMAL
    targets=z.stages(step)
    pin=meta['sha256']
    if (out/'manifest.json').exists():
        proof=z.verify(out,tag,full=True)
        assert proof['checkpoint']==pin and proof['step']==step
        print('ALREADY_PASS',tag,pin,flush=True)
        return
    assert f.verify(path,step)['sha256']==pin
    assert not out.exists() or not any(out.iterdir()), 'Preserve partial output, retry with a fresh --out'
    out.mkdir(exist_ok=True,parents=True)
    assert shutil.disk_usage(out).free>(830000000 if formal else 110000000)
    for sub in ('setup','corrected','rays','depth','body'):(out/sub).mkdir()
    rows,calibrate,params=sources()
    b,actors,phase=restore(path,step,out/'setup')
    from pair_render import settings
    T=np.loadtxt(z.R/'inputs/transform_matrix.txt')
    grid=torch.stack(torch.meshgrid(torch.arange(640,dtype=torch.float32,device='cuda'),
        torch.arange(960,dtype=torch.float32,device='cuda'),indexing='ij')[::-1],dim=-1)
    files={};tracks={};depth={};terms=[];absent=[];body={};tasks=[];views=[];checks={}
    def complete():
        key,view,item,dh=tasks.pop(0).result()
        files[key]=item;views.append(view)
        if dh:depth[key[:-4]+'.npz']=dh
        if len(files)%15==0 or len(files)==len(targets):
            print('PROGRESS',tag,len(files),len(tracks),len(depth),round(time.monotonic()-t0,1),flush=True)
    with torch.no_grad(),phase(True,'coordinate_physical_export'),ThreadPoolExecutor(max_workers=1) as executor:
        for i,c in targets:
            row=rows[i,c];stem=f'{i:03}_{c}'
            low=b.scene.get_physical(i,c)
            cam=n.hi_camera(low,grid,row)
            assert i%5==4 and abs(row['model_timestamp']-cam.timestamp)<1.e-7
            actual_center=cam.camera_center.cpu().numpy()
            expected_center=(T@np.asarray(row['T_source_world_from_camera']))[:3,3]
            np.testing.assert_allclose(actual_center,expected_center,atol=2.e-5,rtol=0.)
            cfg=settings(cam,b.args,b.static.active_sh_degree)
            np.testing.assert_array_equal(np.float32([cfg.tanfovx,cfg.tanfovy]),np.float32([480/cam.fx,320/cam.fy]))
            if i==119 and c==z.CAM[0]:checks=delete_check(b,low,out)
            road=formal and (i,c) in e.c.ROAD
            pkg=b.render(cam,aux=road)
            frame=e.c.image(pkg)
            if formal:
                tracks.update(e.rays(b,cam,pkg,actors,stem,out/'rays'))
                if (i,c) in u.k.BODY:
                    body[stem+'.npz']=u.capture_body(pkg,actors,row,out/'body'/(stem+'.npz'))
            dep=e.deleted(b,cam,pkg,actors) if road else None
            del pkg
            if road:
                parts=e.road_terms(b,cam,dep[0],tag)
                terms.extend(parts)
                keep={v['beam'] for v in parts}
                absent.extend(dict(raw=i,camera=c,beam=v['beam']) for v in e.CHANGES if v['raw']==i and v['beam'] not in keep)
            tasks.append(executor.submit(finish,out,row,frame,dep,calibrate,params,step))
            if len(tasks)>=3:complete()
        while tasks:complete()
    elapsed=time.monotonic()-t0
    proof=dict(status='PASS',tag=tag,step=step,formal=formal,checkpoint=pin,
        checkpoint_path=str(path),source=sha(__file__),binding=sha(z.__file__),optimizer_updates=0,
        plan=sha(z.BUILD),runtime=str(z.R),offsets=sha(z.OFFSET),views_sha=sha(z.VIEWS),
        physical_psnr=float(np.mean([r['psnr'] for r in views])),**checks)
    save(out/'result.json',dict(proof,views=views,rgb='physical 960x640 uncalibrated valid pixels'))
    stamp=dict(proof,evaluation=sha(out/'result.json'),ray_index=z.PINS[z.REF],road_terms=terms,road_absent=absent,
        elapsed=elapsed,gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),boot=f.boot())
    if formal:save(out/'rays/pass.json',dict(stamp,files=tracks))
    size=sum(v.stat().st_size for v in out.rglob('*') if v.is_file())
    assert size<1_000_000_000
    record=dict(stamp,views=len(views),files=files,rays=tracks,depth=depth,body=body,
        cameras=list(z.CAM),resolution=[960,640],held=z.HELD if formal else z.SAMPLE,payload_bytes=size,
        calibration_checkpoint=z.H15,fit=sha(z.FIT),static_points=len(b.static.research_uid),
        dynamic_points=len(b.dynamic.research_uid),inputs={str(p):h for p,h in z.PINS.items()},
        notes=['Frozen H15 fit. No new response calibration. Native physical PNGs are kept in the export root.',
               'Depth is alpha-normalized optical Z in metres. Body samples are even-grid a11 views.',
               'Original held samples, 039 to 054 a11 masks and all 13 a3 deletions use the same translated scene.'])
    z.verify(out,tag,record,full=True)
    z.inspect_runtime()
    save(out/'manifest.json',record)
    print('PASS',tag,step,len(files),len(tracks),len(depth),size,sha(out/'manifest.json'),flush=True)

def check():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    rows,calibrate,params=sources()
    _,manifest,views=e.c.check_sources()
    for key,pin in z.rays.items():e.ray_spec(key,pin)
    for i,c in z.stages(5111):
        stem=f'{i:03}_{c}'
        src=n.ROOT/'H15'/(stem+'.npz')
        assert sha(src)==manifest['files'][src.name]['sha']
        x,t=n.decoded(src.read_bytes())
        rgb=calibrate(rows[i,c],x,t,*params)
        expected=cv2.imread(str(src.parent/'corrected'/(stem+'.png')),1)[:,:,::-1]
        assert np.array_equal(expected,rgb)
    counts=[int(u.body(rows[v])[0].sum()) for v in u.k.BODY]
    assert counts==[389,547,516,473,569,513,498,376]
    assert all(len(z.stages(t))==9 for t in z.REPLAY)
    assert all(len(z.stages(t))==117 for t in z.FORMAL)
    assert 'torch' not in sys.modules or not sys.modules['torch'].cuda.is_initialized()
    print('CHECK_PASS',z.REPLAY,z.FORMAL,len(rows),len(z.rays),len(e.c.ROAD),sha(__file__))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--lock-fd',type=int)
    args=p.parse_args()
    if args.check:check()
    else:
        if not args.out or not args.tag or not z.tag_ok(args.tag):p.error('Specify --out and --tag')
        if args.verify:
            os.environ['CUDA_VISIBLE_DEVICES']=''
            result=z.verify(args.out,args.tag,full=True)
            print('VERIFIED',args.tag,result['checkpoint'])
        else:
            if not args.checkpoint or not args.checkpoint.is_absolute():p.error('Specify an absolute --checkpoint')
            if args.lock_fd is not None:os.environ['H35_LOCK']=str(args.lock_fd)
            with e.slot():collect(args.tag,args.checkpoint,args.out.resolve())

