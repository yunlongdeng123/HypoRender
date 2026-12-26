"""Manual engineering probe. Copy A runtime, restore A read-only, emit 16 front inputs and compact rig masks."""
from refresh import *
import shutil,subprocess
from types import SimpleNamespace
sys.path[:0]=[str(C/'s1_a3_visibility_20261225'),str(C/'s1_median_seam_20261226'),str(ADAPTER.parent)]
import anchor as anchor
import view_query as vq
from compact_io import install,seen
assert __debug__ and anchor.PIN==A_SHA
NATIVE=W/'s1_median_seam_20261226/native/pred/077_CAM_FRONT.png'
NATIVE_SHA='0761622ec4a2805003f4c0486e8926192bd5099611a6a85fad3d331f6b6a6934'

def consumed():
    size=int(subprocess.check_output(['du','-sb',str(DATA)]).split()[0])
    assert size<400_000_000,size
    return size

def preflight(folder):
    start=time.monotonic()
    assert DATA==folder.parent and not folder.is_symlink()
    folder.mkdir(exist_ok=True)
    assert not (folder/'load').exists() and not (folder/'query').exists()
    iso=anchor.pin()
    assert iso.L.LOCK.is_file() and sha(NATIVE)==NATIVE_SHA
    root,src=iso.setup('road')
    runtime=folder/'runtime'
    files=read(root/'build.json')['files']
    def replicate(p):
        q=runtime/p.relative_to(src)
        q.parent.mkdir(parents=True,exist_ok=True)
        assert not q.is_symlink()
        if not q.exists():shutil.copyfile(p,q)
        assert sha(q)==sha(p) and not q.samefile(p)
    def link(p,q):
        if not q.is_symlink():q.symlink_to(p.resolve(),target_is_directory=p.is_dir())
        assert q.exists() and q.resolve()==p.resolve()
    for rel in files:replicate(src/rel)
    for p in [src/'cache',*(src/'inputs').iterdir()]:
        if p.is_dir():link(p,runtime/p.relative_to(src))
        else:replicate(p)
    assert all(sha(runtime/f)==s for f,s in files.items())
    refs=read(runtime/'config_C.json')
    assert refs['source_path']==str(src/'inputs') and not refs['delete_actor_ids'] and not refs['neg_fov']
    env=folder/'teacher_env';env.mkdir(exist_ok=True)
    for name in ['vendor','deps','model.ckpt']:link(ARCHIVE/'teacher_env'/name,env/name)
    weight=env/'model.ckpt'
    assert weight.stat().st_size==10437386879
    git=['git','--no-optional-locks','-C',str(env/'vendor')]
    rev=subprocess.check_output(git+['rev-parse','HEAD']).decode().strip()
    assert rev=='97cdb8634b28708cbd50912d57c52f23c5ffbf09'
    assert not subprocess.check_output(git+['status','--porcelain','--untracked-files=no'])
    check=dict(source=sha(__file__),runtime=anchor.BUILD,checkpoint=A_SHA,adapter=sha(ADAPTER),fixed_view=NATIVE_SHA,
               files=len(files),detached_transform=True,teacher_file_size=weight.stat().st_size,
               vendor_revision=rev,teacher_sha256_required_at_load=FIXED,runner=sha(RUNNER))
    stamp=folder/'prepared.json'
    if stamp.exists():assert read(stamp)['integrity']==check,'preflight changed; use fresh trial'
    else:save(stamp,dict(integrity=check,elapsed_s=time.monotonic()-start,initial_bytes=consumed()))
    print('pinned',folder.name,len(files),consumed(),time.monotonic()-start,flush=True)
    return iso,src,runtime

def narrow(layer,K,T,valid):
    veh=cv2.dilate(((layer['owner']>0)|(layer['dynamic_alpha']>.01)).astype('uint8'),np.ones((7,7),'B'))>0
    static=(layer['static_alpha']>=.5)&(layer['owner']==0)
    z=layer['depth_m']
    ok=valid&(z>1.)&(z<80.)
    return dict(vehicle=veh,static=static,valid=ok,eligible=static&ok&~veh,rgb=layer['rgb'],depth_m=z,
                T_source_world_from_camera=T,K=K)
def compact(front,left,right):
    front['eligible'][:50]=False
    front['seen']=pv.project(front,left)|pv.project(front,right)
    return front
def pack_test():
    q=ARCHIVE/'road/query'
    m=read(q/'manifest.json')
    total=0
    for i,f in enumerate(m['frames']):
        d={}
        for name,row in f['views'].items():
            old=pv.view(q,row)
            with np.load(q/row['file']) as a:
                v=narrow(a,a['K'],a['T_source_world_from_camera'],a['valid'])
            assert all(np.array_equal(v[k],old[k]) for k in v)
            d[name]=v
        front=compact(d['front'],d['front_left'],d['front_right'])
        with np.load(ARCHIVE/'vc01/target'/f'{i:03}.npz') as a:
            assert np.array_equal(front['seen'],a['visible'])
        data=io.BytesIO()
        np.savez_compressed(data,**front)
        total+=data.tell();data.seek(0)
        with np.load(data) as a:assert all(np.array_equal(a[k],v) for k,v in front.items())
    print('48 student views, 16 visibility masks, exact archive replay; front bytes',total)
    return total

def emit(b,folder,torch):
    rig,records,right,obs=vq._rig(b,77)
    ids=np.asarray(b.bank.actor_ids,dtype='int16')
    q=folder/'query';q.mkdir();(q/'teacher').mkdir()
    meta=dict(raw=77,step=int(b.step),teacher_camera='CAM_FRONT',edited=[],checkpoint=str(anchor.FILE),
        checkpoint_sha256=A_SHA,source='frozen_student_render_only',generator=sha(__file__),adapter_sha256=sha(ADAPTER),
        calibration_sha256=vq.VIEWS_SHA,anchor_metadata_sha256=obs,actor_ids=ids.tolist(),
        right_source_world=right.tolist(),source_world_to_model=np.asarray(rig.transform).tolist(),
        model_units_per_m=float(b.scale),teacher_from_student=vq.A.tolist(),crop_xywh=[0,50,480,270],
        resize='PIL Lanczos',frames=[])
    with torch.no_grad():
        for i,dist in enumerate(np.linspace(0.,2.,16)):
            f=dict(index=i,right_m=float(dist),views={})
            trio={}
            for name,(v,valid,indices) in records.items():
                cam,T,K=vq._camera(rig,v,valid,right*dist)
                trio[name]=narrow(vq._layers(b,cam,ids),K,T,valid)
                timing={k:v[k] for k in ['timestamp_s','model_timestamp','frame_timestamp_us','exposure_offset_ms','shutter_s']}
                f['views'][name]=dict(camera=cam.camera_name,K=K.tolist(),T_source_world_from_camera=T.tolist(),
                               valid_sha256=v['input_sha256']['valid'],trajectory_raws=indices,**timing)
            front=compact(trio['front'],trio['front_left'],trio['front_right'])
            if i==0:
                diff=abs(front['rgb'].astype(int)-np.asarray(Image.open(NATIVE)))
                assert diff.max()<=1 and diff.mean()<.0001,(diff.max(),diff.mean())
                meta.update(anchor_max=int(diff.max()),anchor_mean=float(diff.mean()))
            file=q/f'{i:03}.npz';np.savez_compressed(file,**front)
            png=q/'teacher'/f'{i:03}.png'
            Image.fromarray(front['rgb'][50:]).resize(vq.OUTPUT,Image.Resampling.LANCZOS).save(png)
            f.update(file=file.name,sha256=sha(file),teacher_sha256=sha(png))
            meta['frames'].append(f)
    assert int(b.step)==meta['step']==5000 and consumed()<300_000_000
    save(q/'manifest.json',meta)
    return meta

def render(folder,iso,src,runtime):
    assert os.environ.get('DISTILL_SLOT')=='exclusive-v1'
    # pilot.sh owns the shared project GPU lock across both independent processes.
    hw=iso.L.hardware()
    t=time.monotonic()
    sys.path.insert(0,str(runtime/'code'))
    import train,torch
    from phase_barrier import phase
    assert train.ROOT==runtime and torch.cuda.get_device_properties(0).total_memory>21*(1<<30)
    torch.set_num_threads(2);install()
    out=folder/'load';out.mkdir()
    cli=SimpleNamespace(method='SH',phase='formal',until=5000,resume=str(anchor.FILE),shared=False,
       evaluate_only=True,shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    native=train.native.create
    def detached(args):
        # Native create rewrites transform_matrix.txt. Only the copy may receive that write.
        original=args.source_path
        assert original==str(src/'inputs')
        args.source_path=str(runtime/'inputs')
        try:return native(args)
        finally:args.source_path=original
    train.native.create=detached
    try:scene,b,_,counts,_,step,_=train.setup(cli,out,write_restore_probe=False)
    finally:train.native.create=native
    a,c=(np.loadtxt(x/'inputs/transform_matrix.txt') for x in (src,runtime))
    assert np.max(abs(a-c))<1.e-9 and np.array_equal(a.astype('f'),c.astype('f'))
    assert len(seen)==199 and step==5000 and not counts['smoke'] and b.shadow_enabled and b.bank.enabled_residual
    assert b.handoff is None and not b.args.neg_fov
    with phase(True,'teacher_probe'):
        meta=emit(b,folder,torch)
    assert iso.verify('road')==anchor.BUILD and sha(anchor.FILE)==A_SHA
    save(folder/'student.json',dict(seconds=time.monotonic()-t,checkpoint=A_SHA,hardware=hw,
        fixed_max=meta['anchor_max'],positions=16,source=sha(__file__),views=48,optimizer_steps=0,
        manifest_sha256=sha(folder/'query/manifest.json'),bytes=consumed()))
    print('student ready',read(folder/'student.json'),flush=True)

if __name__=='__main__':
    tag,mode=sys.argv[1:]
    assert mode in ['--prepare','--render'] and tag.startswith('A')
    folder=trial(tag)
    iso,src,rt=preflight(folder)
    if mode=='--render':render(folder,iso,src,rt)
    else:
        report=read(folder/'prepared.json')
        t=time.monotonic()
        report.update(archive_npz_bytes=pack_test(),archive_mask_equal=16,archive_view_equal=48,
             archive_pack_test_seconds=time.monotonic()-t,gpu_run=False,optimizer_steps=0)
        save(HERE/'records/prepared.json',report)
