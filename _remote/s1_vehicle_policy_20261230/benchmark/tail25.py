#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""A18 physical training-only deletion probe at formal 25K. One immutable JSON per arm.

./tail25.py --check                    # both routes, no CUDA, checkpoint reads or writes
./tail25.py U25 --check                # one CPU route
EXPECTED_BOOT=$(cat /proc/sys/kernel/random/boot_id) CUDA_VISIBLE_DEVICES=0 ./tail25.py U25 --gpu

After formal 25K and the cold export, invoke explicitly with the GPU idle.
The only durable output is tail_U25.json or tail_V25.json next to this script.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

if not __debug__:
    raise RuntimeError('Python assertions required')
if '--gpu' not in sys.argv or '--check' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
SRC=Path(__file__).resolve()
HERE=SRC.parent
R=HERE.parents[1]
W=Path('/root/autodl-tmp/_wsjob')
H=R/'s1_h35_20261227'
N=R/'s1_d_hires_20261227'
T=Path('/root/autodl-tmp/envs/drivingeditor/bin/python')
SLOT=W/'scene065_cut_20261219/fullq/.gpu_slot.lock'
Z25='80059b874abc73895fdfe7e2be8ebb2975a393038342204a86ad0defabc72c30'
ARMS={
    'U25':('s1_vehicle_b6_20261229',
           'fdd2d29fc100423f7facc558d36558b0ca474947df6e96f9f1f80eb5005da632',
           'c6aa5ebcbdce59dfee0cadf4c51311cdad4f65575716d17fdeca7276414e6939'),
    'V25':('s1_vehicle_guarded_20261230',
           'ed0a1da33c090aebba404198d2eca8c9a4a8a7d177159c2690a414f4b2f6108e',
           '731a9a3bc93342ebaec315e40b2267440a115a821d02c9011660a5e07220ab74')}
PINS={H/'scale_z/views/capture.py':'8e2025823e2b6b05773c505004296cb21f9bb8585804f76c9d5ecb3e8a28ff04',
      H/'scale_z/views/bindings.py':'333d7c2627e55ca577ff3ac557a9f7cad0938451dc37e5d2b287ebebb4c6d51b',
      H/'eval/capture.py':'61087bd50552d7af4eca7ad0fd411aeaf18ec50f7b98f4d861060f8ff4e1f2b4',
      N/'fixed.py':'bc999d24ea85baf94a5d320ef5c94bb127201951d58916598e79fb21dd09a3ee',
      N/'native_eval.py':'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda',
      N/'native_rgb.py':'92c51c9e72e160deb00a0c8856564bab93f29749f7043b877cf3841c06f58110'}

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def paths(tag):
    job=W/ARMS[tag][0]
    folder=job/'scale_z/25000'
    return job,folder,job/'score'/tag,folder/'run/complete_025000.pt',HERE/('tail_'+tag+'.json')

def space(job):
    for path in (Path('/'),HERE,job):
        assert path.resolve()==path and path.is_dir() and shutil.disk_usage(path).free>10_100_000_000,path
    assert subprocess.check_output(['findmnt','-n','-o','FSTYPE','/cloud/cloud-s3fs']).strip()==b'fuse.s3fs'

def bind(tag):
    name,actor,screen=ARMS[tag]
    code=R/name
    pins={**PINS,code/'tail_actor.py':actor,code/'screen.py':screen}
    assert all(sha(p)==h for p,h in pins.items())
    assert sha(code/'frozen.json')==sha(W/name/'ready.json')
    sys.path.insert(0,str(code))
    import tail_actor as a
    assert Path(a.__file__)==code/'tail_actor.py' and a.J==W/name and a.B==code
    assert Path(a.c.__file__)==H/'scale_z/views/capture.py' and Path(a.physical.__file__)==N/'native_rgb.py'
    assert Path(a.c.e.__file__)==H/'eval/capture.py' and a.c.e.LOCK==SLOT and SLOT.is_file()
    assert a.FRAMES==(197,198) and a.ACTOR==19 and len(a.VIEWS)==6 and a.z.W==W
    assert not a.torch.cuda.is_initialized()
    a.torch.set_num_threads(1)
    a.torch.set_num_interop_threads(1)
    assert a.torch.get_num_threads()==a.torch.get_num_interop_threads()==a.cv2.getNumThreads()==1
    a.z.inspect_runtime()
    return a,{str(p):v for p,v in {**pins,**a.PINS}.items()}

def evidence(a,tag,fixture=False):
    """Require a sealed formal high stage and its own complete native export."""
    job,folder,score,ck,_=paths(tag)
    if fixture:
        job=W/H.name
        folder=job/'scale_z/25000'
        score=folder/'eval'
        ck=folder/'run/complete_025000.pt'
    assert folder.resolve()==folder and score.resolve()==score
    rp=folder/'receipt.json'
    m=read(rp)
    assert (m['status'],m['kind'],m['mode'])==('Z_TRAIN_COMPLETE','formal','high')
    assert (m['first'],m['last'],m['updates'])==(20001,25000,5000)
    assert m['counters']['optimizer_updates']==25000 and m['counters']['smoke'] is False
    assert m['finished'] and m['checkpoint']==str(ck)
    assert m['sha256']==m['states']['25000'] and m['evaluation']==sha(score/'manifest.json')
    assert m['child_record']==sha(folder/'run/verified_z.json')
    assert all(m[k]==v for k,v in read(folder/'run/verified_z.json').items())
    assert m['log']==sha(folder/'run/steps.jsonl')
    assert m['proof']==sha(folder/'run/finished.json')
    done=read(folder/'run/finished.json')
    assert done['status']=='TRAIN_CHECKPOINT_COMPLETE' and done['step']==25000
    assert done['counters']==m['counters'] and done['checkpoint']==str(ck)
    prev=read(job/'scale_z/20000/receipt.json')
    assert prev['sha256']==m['parent'] and prev['topology_after_15k']==m['topology_after_15k']
    assert prev['counters']['densification_events']==m['counters']['densification_events']
    if fixture:
        assert m['sha256']==Z25
    else:
        assert all(m[k]==v for k,v in read(folder/'stage.json').items())
        assert m['gate']==sha(Path(m['gate_path'])) and m['controller']==sha(R/job.name/'extend/driver.py')
        assert m['pins']['world']==sha(a.z.BUILD) and m['pins']['files'][str(R/job.name/'extend/driver.py')]==m['controller']
        assert not ck.is_symlink() and ck.resolve()==ck
    cert=read(ck.with_suffix('.pt.json'))
    assert cert['step']==25000 and cert['status']=='COMPLETE_STATE_SAVED' and cert['method']=='SH'
    assert cert['sha256']==m['sha256'] and cert['bytes']==ck.stat().st_size
    v=a.z.verify(score,'25000',full=False)
    assert v['checkpoint']==m['sha256'] and v['checkpoint_path']==str(ck) and v['formal'] and v['step']==25000
    assert v['views']==117 and v['cameras']==list(a.z.CAM) and not set(v['held']).intersection(a.FRAMES)
    assert [v['static_points'],v['dynamic_points']]==m['topology_after_15k']
    return dict(step=25000,checkpoint=m['sha256'],checkpoint_path=str(ck),bytes=cert['bytes'],
                receipt=sha(rp),manifest=m['evaluation'],topology=m['topology_after_15k'],
                static_points=v['static_points'],dynamic_points=v['dynamic_points'],
                views_sha=v['views_sha'],plan=v['plan'],updates_in_checkpoint=25000)

def state(n,pose,stats):
    full=stats['full']
    iso,visible=full['isolated']['max'],full['visible']['max']
    if not n or not pose:
        assert iso==visible==0. and full['body_only']['max']==0.
        return 'no_gaussians' if not n else 'inactive_pose'
    if visible>0:
        return 'visible'
    return 'isolated_only' if iso>0 else 'no_rendered_support'

def cpu_check(a,tag):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not a.torch.cuda.is_initialized()
    job,folder,score,ck,dest=paths(tag)
    assert job==a.J and score==a.J/'score'/tag and ck==a.J/'scale_z/25000/run/complete_025000.pt'
    ref=evidence(a,tag,fixture=True)
    actual=evidence(a,tag) if (folder/'receipt.json').is_file() else None
    views,boxes,roster=a.annotations()
    sizes=[]
    for key in a.VIEWS:
        gt,masks,meta=a.inputs(views[key],boxes[key[0]][0])
        assert meta['train'] and gt.shape==(640,960,3)
        sizes.append(int(masks['actor_proxy'].sum()))
    assert sizes==[216,0,0,272,0,0]
    np=a.np
    x=np.zeros((3,4,3),np.float32)
    y=x.copy()
    y[0,0,0]=.125
    mono=np.zeros((3,4),np.float32)
    live=mono.copy()
    live[0,0]=.5
    masks={'full':mono==0,'empty':mono>0}
    data=a.measure(x,x,x,y,mono,mono,mono,mono,masks)
    assert state(0,True,data)=='no_gaussians'
    assert data['full']['shadow_after_body']['changed_u8']==1 and data['empty']['pixels']==0
    assert state(12,False,data)=='inactive_pose' and state(12,True,data)=='no_rendered_support'
    assert state(1,True,a.measure(x,y,x,x,live,mono,mono,mono,masks))=='isolated_only'
    assert state(1,True,a.measure(x,y,x,x,live,live,mono,mono,masks))=='visible'
    assert not a.torch.cuda.is_initialized()
    print(json.dumps(dict(status='CPU_ROUTE_PASS',tag=tag,output=str(dest),checkpoint=str(ck),
          prior_high_fixture=ref['checkpoint'],formal_receipt_available=bool(actual),masks_960=sizes,
          probes=6,states=5,cuda_initialized=False,model_reads=0,writes=0)),flush=True)

class Probe:
    """Observe the existing independent call once, without editing its renderer."""
    def __init__(self,b,a):
        self.b=b
        self.a=a
        self.independent_state=None
    def __getattr__(self,k):
        return getattr(self.b,k)
    def independent(self,cam,actor):
        assert actor==self.a.ACTOR and self.independent_state is None
        packet=self.b.independent(cam,actor)
        rgb,alpha=packet['rgb'],packet['alpha']
        t=self.a.torch
        assert rgb.shape==(3,640,960) and alpha.shape==(1,640,960)
        assert t.isfinite(rgb).all() and t.isfinite(alpha).all()
        support=alpha[0]>=.05
        n=int(support.sum())
        pixels=rgb.permute(1,2,0).detach().cpu().numpy()
        self.independent_state=dict(rendered=True,alpha_ge05=n,
            rgb_abs_max=float(rgb.abs().max()),rgb_premultiplied_float_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
            median_optical_depth_m=None)
        if n:
            z=packet['depth'][0][support]/self.b.scale
            assert t.isfinite(z).all()
            self.independent_state['median_optical_depth_m']=float(z.median())
        return packet

def audit(a,b,proof):
    from common import ACTORS
    from pair_render import settings
    t,np=a.torch,a.np
    assert not t.is_grad_enabled() and b.step==25000 and b.handoff is None and b.shadow_enabled
    assert b.bank.enabled_residual and b.shadow_variant=='domain'
    views,boxes,roster=a.annotations()
    slot=ACTORS.index(a.ACTOR)
    assert list(ACTORS)==list(b.args.dynamic_actor_ids) and b.bank.index[a.ACTOR]==slot
    assert t.where(b.bank.available[:,slot])[0].tolist()==list(a.FRAMES)
    ids=b.dynamic._actor_id==a.ACTOR
    assert ids.ndim==1 and len(ids)==len(b.dynamic._xyz)
    n=int(ids.sum())
    controls=a.controls(b)
    versions=[x._version for x in controls]
    assert [len(b.static._xyz),len(b.dynamic._xyz)]==proof['topology']
    grid=t.stack(t.meshgrid(t.arange(640,device='cuda',dtype=t.float32),
                    t.arange(960,device='cuda',dtype=t.float32),indexing='ij')[::-1],dim=-1)
    transform=np.loadtxt(a.z.R/'inputs/transform_matrix.txt')
    rows=[]
    for key in a.VIEWS:
        raw,cam_name=key
        info=views[key]
        gt,masks,meta=a.inputs(info,boxes[raw][0])
        cam=a.c.n.hi_camera(b.scene.get_physical(raw,cam_name),grid,info)
        assert not cam.legacy_front and abs(cam.timestamp-meta['time'])<1.e-7
        center=(transform@np.asarray(info['T_source_world_from_camera']))[:3,3]
        np.testing.assert_allclose(cam.camera_center.cpu().numpy(),center,atol=2e-5,rtol=0.)
        cfg=settings(cam,b.args,b.static.active_sh_degree)
        np.testing.assert_array_equal(np.float32([cfg.tanfovx,cfg.tanfovy]),np.float32([480/cam.fx,320/cam.fy]))
        pose=bool(b.bank.pose_for(cam)[2][slot])
        probe=Probe(b,a)
        full,off,removed,solo,visible,static,other,source=a.frame(probe,cam,ids,slot,pose)
        st=a.measure(gt,full,off,removed,solo,visible,static,other,masks)
        assert (probe.independent_state is not None)==(bool(n) and pose)
        independent=probe.independent_state or dict(rendered=False,reason=source,alpha_ge05=0,
                     rgb_abs_max=None,rgb_premultiplied_float_sha256=None,median_optical_depth_m=None)
        assert independent['alpha_ge05']==st['full']['isolated']['ge05']
        flags=state(n,pose,st)
        row=dict(meta,pose_available=pose,alpha_source=source,stats=st,independent=independent,
                 state=flags,native_sha256={k:hashlib.sha256(a.c.n.to8(v).tobytes()).hexdigest()
                           for k,v in [('full',full),('body_off',off),('removed',removed)]})
        rows.append(row)
        print('A18',raw,cam_name,n,flags,st['full']['full_vs_removed']['changed_u8'],flush=True)
    t.cuda.synchronize()
    assert [(r['raw'],r['camera']) for r in rows]==a.VIEWS
    assert [r['stats']['actor_proxy']['pixels'] for r in rows]==[216,0,0,272,0,0]
    assert versions==[x._version for x in a.controls(b)] and all(x.grad is None for x in controls)
    assert b.step==25000 and [len(b.static._xyz),len(b.dynamic._xyz)]==proof['topology']
    assert t.equal(ids,b.dynamic._actor_id==a.ACTOR)
    op=b.dynamic._opacity[ids].sigmoid().reshape(-1)
    scale=b.dynamic.get_scaling[ids].amax(1)/b.scale if n else None
    totals=dict(full_u8_changed=sum(v['stats']['full']['full_vs_removed']['changed_u8'] for v in rows),
        actor_u8_changed=sum(v['stats']['actor_proxy'].get('full_vs_removed',{}).get('changed_u8',0) for v in rows),
        full_max_delta=max(v['stats']['full']['full_vs_removed']['max'] for v in rows),
        body_u8_changed=sum(v['stats']['full']['body_only']['changed_u8'] for v in rows),
        shadow_u8_changed=sum(v['stats']['full']['shadow_after_body']['changed_u8'] for v in rows),
        isolated_peak=max(v['stats']['full']['isolated']['max'] for v in rows),
        visible_peak=max(v['stats']['full']['visible']['max'] for v in rows))
    return dict(gaussians=n,actor_gaussians_present=bool(n),max_opacity=float(op.max()) if n else None,
        opacity_above_05=int((op>.05).sum()),median_largest_sigma_m=float(scale.median()) if n else None,
        shadow_strength=float(b.shadow.strength[slot]),totals=totals,rows=rows,roster=roster,
        observations={str(i):v[1] for i,v in boxes.items()})

def idle():
    def query(kind,names):
        return subprocess.check_output(['nvidia-smi','--query-'+kind+'='+names,
               '--format=csv,noheader,nounits'],text=True,timeout=5).strip()
    results=[]
    for _ in range(12):
        # A context can exist at zero utilization. Check both the process list and memory.
        active=query('compute-apps','pid')
        if active:
            raise RuntimeError('GPU already has a compute process')
        lines=query('gpu','uuid,utilization.gpu,memory.used').splitlines()
        assert len(lines)==1,'Expected a single visible GPU'
        ident,util,used=[s.strip() for s in lines[0].split(',')]
        if int(util)==0 and int(used)<512:
            results.append(dict(uuid=ident,util_pct=int(util),used_MiB=int(used)))
            if len(results)==2:
                assert results[0]['uuid']==ident
                return results
        else:
            results=[]
        time.sleep(1)
    raise RuntimeError('GPU did not become idle')

def publish(dest,data):
    blob=(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n').encode()
    with tempfile.NamedTemporaryFile(dir=HERE,prefix='.tail-json-') as tmp:
        tmp.write(blob)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name,dest)
    assert dest.read_bytes()==blob

def gpu(a,tag,pins):
    job,folder,score,ck,dest=paths(tag)
    # Metadata and frozen 25K receipt must pass before any CUDA or NVIDIA query.
    proof=evidence(a,tag)
    assert os.environ.get('EXPECTED_BOOT')==a.c.f.boot()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    assert 'H35_LOCK' not in os.environ and 'Z_SCALE_LOCK' not in os.environ
    if dest.is_symlink() or dest.exists():
        assert dest.is_file() and not dest.is_symlink()
        r=read(dest)
        assert r['source']==sha(SRC) and r['tag']==tag and r['status']=='PASS'
        assert r['evidence']==proof and r['updates']==0 and r['training_only']
        assert [(x['raw'],x['camera']) for x in r['rows']]==a.VIEWS and len(r['rows'])==6
        print('ALREADY_PASS',dest,sha(dest))
        return
    t=a.torch
    start=time.monotonic()
    # Acquire the same nonblocking lock used by the formal drivers.
    with a.c.e.slot():
        assert not t.cuda.is_initialized()
        assert a.c.f.verify(ck,25000)['sha256']==proof['checkpoint']
        assert proof==evidence(a,tag)
        space(job)
        checks=idle()
        assert t.cuda.is_available() and t.cuda.device_count()==1
        with tempfile.TemporaryDirectory(prefix='.tail-'+tag+'-',dir=HERE) as tmp:
            scratch=Path(tmp)
            assert scratch.parent==HERE and scratch.resolve()==scratch
            b,actors,guard=a.c.restore(ck,25000,scratch)
            assert a.ACTOR in actors
            with t.no_grad(),guard(True,'tail_actor'):
                result=audit(a,b,proof)
            assert sha(ck)==proof['checkpoint'] and proof==evidence(a,tag)
            assert not list(scratch.rglob('*.pt'))
            a.z.inspect_runtime()
        space(job)
        report=dict(status='PASS',schema=1,tag=tag,step=25000,actor='a18',track=a.TRACK,label_id=a.ACTOR,
            views=6,raw=list(a.FRAMES),resolution=[960,640],training_only=True,updates=0,optimizer_updates=0,
            source=sha(SRC),tail_actor=sha(Path(a.__file__)),inputs=pins,boot=a.c.f.boot(),evidence=proof,
            manifest=proof['manifest'],checkpoint=proof['checkpoint'],physical_views=proof['views_sha'],
            gpu_idle=checks,peak_MiB=t.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-start,
            protocol=['Six physical training observations only. No held-out score or checkpoint selection.',
                'Frozen SH restore. Uncalibrated native RGB at 960x640, raw 197 and 198, front and both side cameras.',
                'Actor proxy is the repeated valid 480-grid semantic vehicle and instance intersection. Side views have no proxy.',
                'Independent alpha measures isolated support. Visible alpha is the composited owner channel.',
                'body_only suppresses the actor while retaining the shadow caster. shadow_after_body measures additional caster removal.',
                'Deletion is measured in float RGB and saturated rounded uint8. Empty actor sets can still affect shadows.',
                'PASS records audit completion. Check gaussians, per-view states and totals for actual representation.'],**result)
        publish(dest,report)
    print(json.dumps(dict(status='PASS',tag=tag,gaussians=result['gaussians'],totals=result['totals'],
          path=str(dest),sha256=sha(dest),seconds=report['seconds'])),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',nargs='?',choices=ARMS)
    choice=ap.add_mutually_exclusive_group(required=True)
    choice.add_argument('--gpu',action='store_true')
    choice.add_argument('--check',action='store_true')
    opt=ap.parse_args()
    if opt.gpu and not opt.tag:
        ap.error('--gpu requires U25 or V25')
    assert len(os.sched_getaffinity(0))==1 and os.nice(0)==19
    if opt.check and not opt.tag:
        for k in ARMS:
            subprocess.run([str(T),'-IB',str(SRC),k,'--check'],check=True)
        return
    assert Path(sys.executable).resolve()==T.resolve(),'Use the drivingeditor interpreter'
    space(paths(opt.tag)[0])
    a,pins=bind(opt.tag)
    if opt.check:
        cpu_check(a,opt.tag)
    else:
        gpu(a,opt.tag,pins)
if __name__=='__main__':
    main()

