"""Read-only paired edits. Use drivingeditor/bin/python -IBu in a fresh process per model.
  CUDA_VISIBLE_DEVICES='' python -IBu actor_edit.py I10 --check
  EXPECTED_BOOT=$(cat /proc/sys/kernel/random/boot_id) CUDA_VISIBLE_DEVICES=0 python -IBu actor_edit.py S10 --gpu
  CUDA_VISIBLE_DEVICES='' python -IBu actor_edit.py S10 --verify
S10 --check before the checkpoint is created checks the clock, labels and loader only.
"""
import os,sys,argparse,hashlib,json,shutil,fcntl,subprocess,tempfile,inspect,math
from pathlib import Path
from contextlib import contextmanager,nullcontext
from types import SimpleNamespace as NS
if not __debug__:raise RuntimeError('Assertions required')
sys.dont_write_bytecode=True
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import cv2,numpy as np
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
SRC=Path(__file__).resolve();HERE=SRC.parent
OLD=HERE.parent/'s1_identity_20261230'
W=Path('/root/autodl-tmp/_wsjob')
J=W/HERE.name;I=W/OLD.name
PLAN=HERE.parent/'s1_robust_20261230/edit_plan.json'
PIN='6420e8c5998704185c120fc01af93917548aae53dcd20c865f1b01228d358f50'
FRAMES=W/'s1_multiview_a9_20261204/data/frames.json'
OPS=['identity','delete','left','right']
CAMS=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
SHAPE=(640,960)
def read(path):return json.loads(path.read_bytes())
def digest(data):return hashlib.sha256(data).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for z in iter(lambda:f.read(4<<20),b''):h.update(z)
    return h.hexdigest()
def space(extra=0):
    free=min(shutil.disk_usage(p).free for p in ('/',J))
    assert free>10_000_000_000+extra,free
    return free
def protect():
    # Secondary guard in addition to scratch-bound scene factory, write probes disabled.
    def deny(p):
        if isinstance(p,(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(p)).resolve()
            if any(path==z or path.is_relative_to(z) for z in (I,OLD,J/'runtime',HERE)):
                raise PermissionError('Frozen edit source: '+str(path))
    def guard(ev,args):
        if ev=='open':
            if args[2]&(os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREAT|os.O_TRUNC):deny(args[0])
        elif ev in ('os.remove','os.rmdir','os.truncate','os.chmod','os.chown','os.utime'):deny(args[0])
        elif ev in ('os.link','os.rename','os.symlink'):deny(args[0]);deny(args[1])
        elif ev=='os.mkdir' and not Path(os.fsdecode(args[0])).is_dir():deny(args[0])
    sys.addaudithook(guard)
def bind(model,light=False):
    # Exactly one runtime per interpreter. Never load the other model's train modules.
    assert not any(k in sys.modules for k in ('child597','render_new','build_runtime','identity_gate','train','editable_models'))
    src=OLD if model=='I10' else HERE
    job=W/src.name;rt=job/'runtime'
    sys.path.insert(0,str(src))
    import render_new as rn
    ch=rn.ch
    assert rn.J==ch.J==job and rn.R==ch.R==rt and rn.hist.WORK==job
    for name in ('child597','render_new','identity_gate','build_runtime'):
        assert Path(sys.modules[name].__file__).resolve()==src/(name+'.py')
    # Light mode reads only metadata and the small plan. The normal check, GPU
    # and verification modes always validate all cold-render and checkpoint pins.
    if light:
        inf=dict(runtime=str(rt),views_path=str(rt/'views.json'),views_sha=sha(rt/'views.json'),
            training_views=597,training_split='all_597',pins=sha(ch.LOCK))
    else:inf=rn.info()
    rows,T=rn.hist.geometry(read(rt/'views.json'),inf)
    scale=float(np.linalg.norm(T[:3,0]));rot=T[:3,:3]/scale
    np.testing.assert_allclose(rot.T@rot,np.eye(3),rtol=0,atol=1.e-8)
    assert np.linalg.det(rot)>0 and scale>0
    cfg=read(rt/'config_C.json')
    job_out=J/'edits'/model
    assert job_out.resolve()==job_out and job_out.is_relative_to(J)
    return NS(model=model,light=light,src=src,job=job,rt=rt,rn=rn,ch=ch,rows=rows,T=T,rot=rot,scale=scale,out=job_out,
              pin=inf['pins'],cfg=cfg,actors=cfg['dynamic_actor_ids'],dz=read(rt/'inputs/s1_dz.json')['dz_m'])
def inventory(c):
    assert sha(PLAN)==PIN
    p=read(PLAN)
    assert p['operations']==OPS and p['grid']==[960,640] and p['actor_views']==210 and p['planned_per_model']==840
    for k,path in [('anchors',I/'delete_plan.json'),('frames',FRAMES),('script',PLAN.parent/'comparison_plan.py'),
                   ('views',c.rt/'views.json'),('masks',c.job/'masks/manifest.json')]:
        assert sha(path)==p['bindings'][k],k
    assert p['bindings']['ours']==read(I/'REVIEW_HOLD.json')['checkpoint']
    assert read(I/'REVIEW_HOLD.json')['training_permitted'] is False
    assert sha(PLAN.parent/'common.json')==p['reconstruction']['reference']
    tags=read(PLAN.parent/'common.json')['mapping']['common']
    assert len(tags)==14 and set(tags)=={r['actor'] for r in p['requests']} and len(p['requests'])==14
    anchors=read(I/'delete_plan.json')['items']
    frames=read(FRAMES)
    masks=read(c.job/'masks/manifest.json')
    assert masks['actors']==c.actors
    c.masks={(r['raw'],r['camera']):r for r in masks['rows']}
    assert len(c.masks)==len(c.rows)==597
    roster=read(c.rt/'evidence/actor_roster.json')
    coverage=read(c.job/'masks/coverage.json') if c.light else None
    selected=set();visible=0
    for request in p['requests']:
        target=request['ours_owner'];tag=request['actor'];uuid=request['track']
        ref=request['anchor'];i=ref['raw']
        assert target in c.actors and tag=='a'+str(target-1) and roster[str(target)]==uuid
        assert ref in anchors and ref['code']==target
        obj,=[v for v in frames[i]['objects'] if v['track_id']==uuid]
        heading=obj['heading_vehicle']
        direction=np.asarray(frames[i]['T_world_from_ego'])[:3,:3]@[-math.sin(heading),math.cos(heading),0.]
        direction[2]=0;direction*=.75/np.linalg.norm(direction)
        for op,sign in [('left',1),('right',-1)]:
            d=np.asarray(request['offsets_world_m'][op])
            np.testing.assert_allclose(d,direction*sign,atol=1e-9,rtol=0)
            np.testing.assert_allclose(np.linalg.solve(c.T[:3,:3],(c.rot@d)*c.scale),d,atol=1e-9,rtol=0)
        lo=max(0,min(i-2,194))
        assert [(k['raw'],k['camera']) for k in request['keys']]==[(u,n) for u in range(lo,lo+5) for n in CAMS]
        for key in request['keys']:
            u,name=key['raw'],key['camera'];m=c.masks[u,name]
            assert (tag,u,name) not in selected
            selected.add((tag,u,name))
            for v in {u,min(198,round((c.rows[u,name]['model_timestamp']+1.98)/.02))}:
                assert uuid in {o['track_id'] for o in frames[v]['objects']}
            path=c.job/'masks'/m['file']
            assert m['sha256']==c.rows[u,name]['input_sha256']['quality']
            if c.light:
                assert coverage[m['file']]['physical']['positive'][c.actors.index(target)]==key['mask_480']
            else:
                assert sha(path)==m['sha256']
                with np.load(path,allow_pickle=False) as z:labels=z['physical']
                assert labels.shape==(320,480) and int((labels==target).sum())==key['mask_480']
            visible+=int(key['mask_480']>0)
    assert len(selected)==210
    c.plan=p
    c.keys=selected
    print('PLAN',c.model,'actor_views',len(selected),'mask_positive',visible,'checkpoint_pending',not (c.job/'READY_FOR_CPU.json').exists(),flush=True)
def checkpoint(c,required):
    # Cold rendering is allowed only against a completed, frozen 10K export.
    job=c.job
    stop=job/'STOP_AT_10000.json';ready=job/'READY_FOR_CPU.json'
    if not required and c.model=='S10' and not ready.exists():return False
    st,done=read(stop),read(ready)
    fit=Path(st['fit']);ck=fit/'10000/complete_010000.pt'
    assert fit.parent==job and ck.resolve()==ck
    proof=read(fit/'F10.json')
    assert sha(fit/'F10.json')==done['proof']
    assert st['hardware']['pins']==c.pin==read(ck.parent/'bound.json')['pins']
    assert st['hardware']['trainer']==sha(c.src/'child597.py')
    assert proof['views']==597 and proof['status']=='PASS' and not proof['smoke']
    mf=job/'F10/manifest.json';ref=read(mf)
    assert proof['manifest']==sha(mf) and proof['updates']==0
    assert ref['status']=='PASS' and ref['physical'] and not ref['legacy_front'] and ref['views']==597
    assert ref['resolution']==[960,640] and ref['views_sha']==c.plan['bindings']['views']
    assert ref['runtime']==str(c.rt) and ref['pins']==c.pin and ref['code']==sha(c.src/'render_new.py')
    assert ref['checkpoint_path']==str(ck) and not ref['optimizer_updates']
    m=read(ck.with_suffix('.pt.json')) if c.light else c.ch.checkpoint(ck)
    assert m['method']=='SH' and m['status']=='COMPLETE_STATE_SAVED' and m['bytes']==ck.stat().st_size
    assert m['sha256']==st['checkpoint']==done['checkpoint']==proof['checkpoint']==ref['checkpoint']
    assert m['step']==st['step']==done['step']==proof['step']==ref['step']==10000
    if c.model=='I10':
        assert m['sha256']==c.plan['bindings']['ours']==read(job/'handoff_verified.json')['checkpoint']
    else:assert m['sha256']!=c.plan['bindings']['ours']
    c.ck=ck;c.meta=m;c.ref=ref;c.refpin=sha(mf)
    seen=set()
    for tag,i,name in sorted(c.keys):
        k=i,name
        if k in seen:continue
        seen.add(k)
        key=c.rn.hist.name(k);file=ref['files'][key]
        assert file['physical'] and not file['legacy_front'] and (file['raw'],file['camera'])==k
        assert file['model_timestamp']==c.rows[k]['model_timestamp'] and file['timestamp_s']==c.rows[k]['timestamp_s']
        assert file['native_path']==str(job/'F10'/key) and (job/'F10'/key).is_file()
        if not c.light:assert sha(job/'F10'/key)==file['native']
    return True
def masks(c,key,target):
    from native_rgb import get_physical_valid
    path=c.job/'masks'/c.masks[key]['file']
    with np.load(path,allow_pickle=False) as z:label=z['physical']
    labels=cv2.resize(label,(960,640),interpolation=cv2.INTER_NEAREST)
    valid=get_physical_valid(key[1]).cpu().numpy().astype(bool)
    assert valid.shape==labels.shape==SHAPE and valid.any()
    inside=valid&(labels==target)
    other=valid&(labels!=0)&(labels!=255)&~inside
    halo=cv2.dilate(inside.astype('B'),np.ones((25,25),'B'))>0
    return valid,inside,other,valid&~halo

def projected(c,k,p):
    # Model frame includes a single per-raw vertical shift, shared with the camera.
    v=c.rows[k];pose=np.asarray(v['T_source_world_from_camera'])
    xyz=np.linalg.solve(c.T[:3,:3],np.asarray(p)-c.T[:3,3])
    optical=pose[:3,:3].T@(xyz-pose[:3,3])
    depth=float(optical[2]);uv=None
    if depth>1.e-6:uv=(2*(np.asarray(v['K'])@optical)[:2]/depth).tolist()
    xyz[2]-=c.dz[k[0]]
    return xyz,uv,depth
def avg(m,v):return float(v[m].mean(dtype=np.float64)) if m.any() else None
def weighted_xy(x):
    s=cv2.moments(np.ascontiguousarray(x,dtype='f'))
    return [s['m10']/s['m00'],s['m01']/s['m00']] if s['m00']>1e-6 else None
def channels(owner,alpha,regions):
    valid,inside,other,far=regions
    assert np.isfinite(owner).all() and np.isfinite(alpha).all() and owner.shape==alpha.shape==SHAPE
    assert owner.min()>-1.e-4 and owner.max()<1.001
    return dict(owner_mass=float(owner[valid].sum(dtype=float)),owner_xy=weighted_xy(owner*valid),
        owner_inside=float(owner[inside].sum(dtype=float)),owner_other=float(owner[other].sum(dtype=float)),
        owner_pixels=int(((owner>=.5)&valid).sum()),owner_mean=avg(inside,owner),
        alpha_inside=avg(inside,alpha),alpha_far=avg(far,alpha))
def shadow_stats(on,off,regions):
    valid,inside,other,far=regions
    # Positive = darkening caused by this caster. Floating, clipped RGB in [0,1].
    x=(off-on).mean(2)
    assert np.isfinite(x).all() and x.shape==SHAPE
    return dict(mode='same_geometry_exclude_one_caster',support_pixels=int(valid.sum()),
        mae=avg(valid,np.abs(x)),mean=avg(valid,x),inside=avg(inside,x),outside=avg(valid&~inside,x),
        companion=avg(other,x),distant=avg(far,x),peak=float(x[valid].max()),
        pixels_ge_1_255=int((valid&(x>=1/255)).sum()),xy=weighted_xy(x.clip(min=0)*valid))
@contextmanager
def exclude_caster(b,target):
    # Only ReceiverShadow.factor sees deletion. All geometry, colors and opacities stay fixed.
    caster=b.shadow
    assert 'factor' not in vars(caster)
    original=caster.factor
    calls=[]
    def single(x,positions,quaternions,dims,available,delete=None):
        assert delete is None
        calls.append(len(x))
        return original(x,positions,quaternions,dims,available,delete=target)
    caster.factor=single
    try:yield
    finally:del caster.factor
    assert calls and sum(calls)>0 and 'factor' not in vars(caster)
def rgb(c,packet):
    import torch
    x=packet['render']
    assert x.shape==(3,*SHAPE) and torch.isfinite(x).all()
    return x.detach().permute(1,2,0).clamp(0,1).cpu().numpy()
def stamp(b):
    tensors=[getattr(o,a) for o in [b.static,b.dynamic] for a in ('_xyz','_opacity','_scaling','_rotation','_features_dc','_features_rest')]
    tensors+=[b.dynamic._actor_id,b.bank.residual,b.bank.base_positions,b.bank.base_quaternions,
              b.shadow.strength,b.shadow.light,b.shadow.softness]
    return [(x.data_ptr(),x._version) for x in tensors]
def frame(c,b,r,key,cam):
    import torch
    i,name=key['raw'],key['camera'];k=i,name
    target=r['ours_owner'];actor=r['actor'];j=c.actors.index(target)
    regions=masks(c,k,target)
    filename=c.rn.hist.name(k)
    original=c.ref['files'][filename]['native']
    fixed=c.rn.hist.image(c.job/'F10'/filename,original)
    folder=c.out/actor/Path(filename).stem
    assert folder.resolve()==folder and folder.is_relative_to(c.out)
    folder.mkdir(parents=True,exist_ok=True)
    assert not cam.legacy_front and cam.raw==i and cam.camera_name==name
    assert (cam.image_width,cam.image_height)==(960,640)
    base=b.bank.pose_for(cam)
    assert bool(base[2][j]) and not torch.is_grad_enabled() and b.shadow_enabled
    pos0=base[0][j].double().cpu().numpy()
    x0,_,_=projected(c,k,pos0)
    channel=5+j
    result=dict(actor=actor,raw=i,camera=name,track=r['track'],code=target,source=original,
         mask_480=key['mask_480'],mask_960=int(regions[1].sum()),valid_pixels=int(regions[0].sum()),
         owner_channel=channel,strength=float(b.shadow.strength[j]),sha256={},metrics={})
    for op in OPS:
        d=np.array(r['offsets_world_m'].get(op,[0.,0.,0.]),dtype=float)
        # translated_actor consumes metric displacements in the NORMALIZED BASIS,
        # then applies the scalar similarity scale internally. Never apply the offset twice.
        scope=b.translated_actor(target,(c.rot@d).tolist()) if op in ('left','right') else nullcontext()
        with scope:
            p,q,av=b.bank.pose_for(cam)
            expect=base[0].clone();expect[j]+=p.new_tensor(c.T[:3,:3]@d)
            torch.testing.assert_close(p,expect,rtol=0,atol=5e-7)
            assert torch.equal(q,base[1]) and torch.equal(av,base[2])
            x,xy,z=projected(c,k,p[j].double().cpu().numpy())
            np.testing.assert_allclose(x-x0,d,rtol=0,atol=5.e-5)
            pkt=b.render(cam,delete=target if op=='delete' else None,aux=False)
            ft=pkt['feature'];a=pkt['alpha'][0]
            assert tuple(ft.shape)==(5+len(c.actors),*SHAPE)
            closure=float((ft[4:].sum(0)-a).abs().max())
            assert closure<.001
            owner=ft[channel].cpu().numpy()
            metrics=channels(owner,a.cpu().numpy(),regions)
            metrics.update(closure=closure,delta_world_m=d.tolist(),measured_world_m=(x-x0).tolist(),
                center_px=None if op=='delete' else xy,center_world_m=None if op=='delete' else x.tolist(),
                center_depth_m=None if op=='delete' else z)
            image=rgb(c,pkt);u8=c.cap.n.to8(image)
            if op=='identity':
                before=u8
                drift=cv2.absdiff(fixed,u8)
                result['replay']=dict(mae=float(drift.mean()),maximum=int(drift.max()),changed_pixels=int(drift.any(2).sum()))
                assert drift.mean()<.01 and drift.max()<=2,(k,result['replay'])
            if op=='delete':
                assert not np.count_nonzero(owner)
                metrics['shadow']=dict(mode='caster_removed_with_target')
            else:
                with exclude_caster(b,target):off=b.render(cam,aux=False)
                same_alpha=float((a-off['alpha'][0]).abs().max())
                same_owner=float((ft[channel]-off['feature'][channel]).abs().max())
                assert max(same_alpha,same_owner)<1.e-4
                metrics['shadow']=shadow_stats(image,rgb(c,off),regions)
                metrics['shadow'].update(alpha_max_delta=same_alpha,owner_max_delta=same_owner)
                del off
            diff=cv2.absdiff(before,u8).mean(2)
            metrics['rgb_mae_u8']={label:avg(mask,diff) for label,mask in zip(('valid','inside','other','far'),regions)}
            path=folder/(op+'.png')
            data=c.rn.hist.png(u8)
            c.rn.hist.publish(path,data)
            result['sha256'][op]=digest(data)
            result['metrics'][op]=metrics
            del pkt,ft,a
        assert all(torch.equal(x,y) for x,y in zip(base,b.bank.pose_for(cam)))
    return result
def verify(c,doc):
    assert doc['status']=='PASS' and doc['model']==c.model and doc['plan']==PIN
    assert doc['grid']==[960,640] and doc['operations']==OPS and doc['updates']==0
    assert doc['checkpoint']==c.meta['sha256'] and doc['pins']==c.pin
    assert doc['code']==sha(SRC)
    assert doc['source_manifest']==c.refpin and sha(c.job/'F10/manifest.json')==c.refpin
    rows=doc['rows']
    assert len(rows)==210 and {(x['actor'],x['raw'],x['camera']) for x in rows}==c.keys
    requests={r['actor']:r for r in c.plan['requests']}
    for row in rows:
        tag=row['actor'];req=requests[tag]
        assert row['track']==req['track'] and row['code']==req['ours_owner']
        file=c.rn.hist.name((row['raw'],row['camera']))
        assert c.ref['files'][file]['native']==row['source']
        assert row['replay']['mae']<.01 and row['replay']['maximum']<=2
        assert set(row['metrics'])==set(row['sha256'])==set(OPS)
        for op in OPS:
            path=c.out/tag/Path(file).stem/(op+'.png')
            assert path.resolve()==path and sha(path)==row['sha256'][op],path
            q=row['metrics'][op]
            assert q['closure']<.001
            wanted=req['offsets_world_m'].get(op,[0.,0.,0.])
            np.testing.assert_allclose(q['measured_world_m'],wanted,atol=5e-5,rtol=0)
            if op=='delete':
                assert q['owner_mass']==q['owner_pixels']==0 and q['shadow']['mode']=='caster_removed_with_target'
            else:
                assert q['shadow']['mode']=='same_geometry_exclude_one_caster'
                assert max(q['shadow']['alpha_max_delta'],q['shadow']['owner_max_delta'])<1.e-4
    assert len(list(c.out.glob('a*/*/*.png')))==840
    print('VERIFIED',c.model,840,'operations',flush=True)
def setup_route(c,scratch):
    c.tr,c.cap=c.rn.route(scratch)
    assert c.tr.ROOT==c.rt and Path(sys.modules['editable_models'].__file__)==c.rt/'base_code/editable_models.py'
    assert Path(sys.modules['rendering'].__file__)==c.rt/'code/rendering.py'
    assert c.tr.ACTORS==c.actors and not c.tr.torch.cuda.is_initialized()
    assert sys.modules['phase_barrier'].DIR==scratch/'coordination'
    # Catch mismatches before the scene loader writes its normalization probe.
    captures=inspect.getclosurevars(np.savetxt).nonlocals
    if 'src' in captures:
        assert Path(c.cfg['source_path'])/'transform_matrix.txt'==captures['src'],captures['src']
        assert captures['dst'].parent==scratch
    assert all(hasattr(c.tr.FullRenderer,k) for k in ('translated_actor','_factor','render'))
    return c.tr.torch
def cpu(c):
    with tempfile.TemporaryDirectory(prefix='.actor-check-',dir=J) as root:
        torch=setup_route(c,Path(root))
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
        # Geometry, mask joins and synthetic statistic checks. No synthetic images are saved.
        counts=[]
        for r in c.plan['requests']:
            v=r['anchor'];key=v['raw'],v['camera']
            valid,inside,other,far=masks(c,key,r['ours_owner'])
            assert inside.any() and not (inside&other).any()
            counts.append(int(inside.sum()))
            pose=np.asarray(c.rows[key]['T_source_world_from_camera'])
            xyz=pose[:3,3]+pose[:3,2]*10.
            src=c.T[:3,:3]@xyz+c.T[:3,3]
            world,uv,z=projected(c,key,src)
            np.testing.assert_allclose(uv,np.array(c.rows[key]['K'])[:2,2]*2,atol=1e-7,rtol=0)
            for delta in r['offsets_world_m'].values():
                q,_,_=projected(c,key,src+c.scale*(c.rot@delta))
                np.testing.assert_allclose(q-world,delta,atol=1e-9,rtol=0)
        own=inside.astype('f')
        assert channels(own,own,(valid,inside,other,far))['owner_mass']==counts[-1]
        assert weighted_xy(np.zeros((9,9),'f')) is None
        assert shadow_stats(np.zeros((*SHAPE,3),'f'),np.zeros((*SHAPE,3),'f'),(valid,inside,other,far))['mean']==0
        class Probe:
            def factor(self,*args,delete=None):return delete
        mock=NS(shadow=Probe())
        with exclude_caster(mock,7):assert mock.shadow.factor([0],None,None,None,None)==7
        assert mock.shadow.factor([]) is None
        assert not torch.cuda.is_initialized()
        print('CPU',c.model,'anchors',len(counts),'mask_pixels',sum(counts),'source',str(c.src),flush=True)
def export(c,root):
    torch=setup_route(c,root);tr=c.tr
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    cli=c.ch.NS(method='SH',phase='formal',until=10000,resume=str(c.ck),shared=False,evaluate_only=True,
          shadow_objective='domain',shadow_geometry='R',checkpoint_only=True,full_interface=False)
    # Fail before any accidental optimizer step, including during restoration.
    from torch.optim import optimizer
    def forbidden(*a,**kw):raise RuntimeError('No optimizer steps during read-only edits')
    if hasattr(optimizer,'register_optimizer_step_pre_hook'):
        guard=optimizer.register_optimizer_step_pre_hook(forbidden)
    with torch.enable_grad():
        scene,b,_,counters,origin,n,witness=tr.setup(cli,root,write_restore_probe=False)
    assert not witness and n==b.step==counters['optimizer_updates']==10000 and not counters['smoke']
    assert b.shadow_enabled and b.handoff is None and b.bank.enabled_residual and not b.args.neg_fov
    assert read(root/'transform.json')['float32_equal'] and len(scene.getTrainCameras())==597 and not tr.VAL
    assert origin==c.meta['origin'] and list(b.bank.actor_ids)==c.actors==list(b.shadow.actor_ids)
    assert hasattr(b.bank,'_scan_offset')==(c.model=='S10')
    np.testing.assert_allclose(b.bank.transform,c.T,rtol=0,atol=1e-8)
    assert abs(b.scale-c.scale)<1e-9
    start=stamp(b)
    results=[]
    with torch.no_grad(),tr.phase(True,'paired_fixed_view_edits'):
        grid=torch.stack(torch.meshgrid(torch.arange(640,device='cuda',dtype=torch.float32),
              torch.arange(960,device='cuda',dtype=torch.float32),indexing='ij')[::-1],dim=-1)
        for r in c.plan['requests']:
            free=space(2_000_000_000)
            for v in r['keys']:
                k=v['raw'],v['camera']
                camera=c.cap.n.hi_camera(b.scene.get_physical(*k),grid,c.rows[k])
                results.append(frame(c,b,r,v,camera))
            assert start==stamp(b) and b.step==10000
            print('EDIT',c.model,r['actor'],len(results),'of 210','free',free,flush=True)
        torch.cuda.synchronize()
    assert c.ch.checkpoint(c.ck)==c.meta and not list(root.rglob('*.pt'))
    assert b.step==counters['optimizer_updates']==10000 and stamp(b)==start
    doc=dict(status='PASS',model=c.model,schema='scene065.paired_actor_edits.v1',plan=PIN,checkpoint=c.meta['sha256'],
        grid=[960,640],operations=OPS,rows=results,step=10000,updates=0,source_manifest=c.refpin,
        pins=c.pin,code=sha(SRC),runtime=str(c.rt),process=os.getpid(),boot=os.environ['EXPECTED_BOOT'],
        regressions=dict(max_absolute=max(x['replay']['maximum'] for x in results),
            max_mae=max(x['replay']['mae'] for x in results),max_owner_closure=max(q['closure'] for x in results for q in x['metrics'].values())),
        definitions=['RGB PNG, same physical camera and time, no calibration. Owner integrals use optical validity. owner_xy is the opacity-weighted raster centroid [x,y] on zero-based pixel indices. center_px is the projected annotated center with learned correction, K scaled to 960.',
            'Positive shadow means darkening. Each control excludes only this caster while keeping the exact edited geometry, all other casters and illumination. Shadow MAE uses mean clipped RGB in [0,1]. Deletion removes actor and caster jointly. No control image is substituted for an edit.',
            'Translations in world metres at anchor heading. A zero owner mass or a projected point outside the image is retained. Rendering is not a collision or visibility verdict.'])
    verify(c,doc)
    c.rn.hist.publish(c.out/'manifest.json',(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
    print('PASS',c.model,sha(c.out/'manifest.json'),flush=True)
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('model',choices=['I10','S10'])
    mode=arg.add_mutually_exclusive_group(required=True)
    for opt in ['check','gpu','verify']:mode.add_argument('--'+opt,action='store_true')
    arg.add_argument('--light',action='store_true',help='Metadata and geometry only. Only valid with --check.')
    a=arg.parse_args()
    if a.light and not a.check:arg.error('--light requires --check')
    assert sys.flags.isolated and os.environ.get('CUDA_VISIBLE_DEVICES')==('0' if a.gpu else '')
    if not a.gpu:
        os.nice(19-os.nice(0))
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    print('SPACE',space(2_000_000_000 if a.gpu else 0),flush=True)
    protect()
    c=bind(a.model,a.light)
    inventory(c)
    complete=checkpoint(c,not a.check)
    if a.light:
        for v in c.plan['requests']:
            k=v['anchor']['raw'],v['anchor']['camera']
            pose=np.asarray(c.rows[k]['T_source_world_from_camera'])
            p=c.T[:3,:3]@(pose[:3,3]+pose[:3,2]*10.)+c.T[:3,3]
            xyz,uv,depth=projected(c,k,p)
            np.testing.assert_allclose(uv,2*np.asarray(c.rows[k]['K'])[:2,2],rtol=0,atol=1.e-7)
            for d in v['offsets_world_m'].values():
                q=projected(c,k,p+c.scale*(c.rot@d))[0]
                np.testing.assert_allclose(q-xyz,d,atol=1e-9,rtol=0)
        print('METADATA_ONLY',c.model,sha(SRC),flush=True)
        return
    if a.check:
        cpu(c)
        print('INPUTS_READY' if complete else 'STATIC_ONLY_AWAITING_10K',c.model,sha(SRC),flush=True)
        return
    if a.verify:
        verify(c,read(c.out/'manifest.json'))
        return
    assert os.environ['EXPECTED_BOOT']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    with c.ch.SLOT.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        if (c.out/'manifest.json').exists():
            verify(c,read(c.out/'manifest.json'))
            return
        c.out.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.actor-edit-',dir=c.out) as scratch:export(c,Path(scratch))
if __name__=='__main__':main()

