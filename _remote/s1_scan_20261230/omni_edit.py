#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Scene 065 paired intervention export. No optimization, no writes to the fitted experiment.

CPU: CUDA_VISIBLE_DEVICES='' ./omni_edit.py --check
GPU: EXPECTED_BOOT=$(cat /proc/sys/kernel/random/boot_id) CUDA_VISIBLE_DEVICES=0 ./omni_edit.py --gpu
CPU: CUDA_VISIBLE_DEVICES='' ./omni_edit.py --verify

The measured edit is a rigid translation before view-dependent color, or a complete
point-set subtraction before rasterization. No foreground matting or inpainting.
"""
import argparse,collections,contextlib,fcntl,hashlib,io,json,os,pickle,shutil,sys,tempfile,time,zipfile
from pathlib import Path

if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):
    raise RuntimeError('Use the supplied interpreter with -IB and assertions enabled')
SRC=Path(__file__).resolve()
HERE=SRC.parent
BASE=HERE.parent/'s1_vehicle_full_20261230'
PLAN=HERE.parent/'s1_robust_20261230/edit_plan.json'
W=Path('/root/autodl-tmp/_wsjob')
I=W/'s1_identity_20261230'
J=W/'s1_scan_20261230'
OUT=J/'edits/Omni40'
REF=W/'s1_vehicle_full_20261230/Omni40'
SC=W/'OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065'
ROSTER=I/'runtime/evidence/actor_roster.json'
FRAMES=W/'s1_multiview_a9_20261204/data/frames.json'
OPS=('identity','delete','left','right')
MODELS={'Background','RigidNodes','DeformableNodes','Sky','Affine','CamPose'}
assert HERE==Path('/root/HypoRender/_remote')/J.name
def digest(b):
    return hashlib.sha256(b).hexdigest()

assert digest((BASE/'render_omni597.py').read_bytes())=='040411860668790d004c52b22c6253ef269e639d147015c6f92687d57d54227f'
assert digest((BASE/'omni_offline.py').read_bytes())=='b97aae649a1bf4ce6458fe417194aacc3a68d8aabbd807e86dc350defecf206a'
sys.path.insert(0,str(BASE))
from omni_offline import job
assert Path(job.__file__)==BASE/'render_omni597.py' and Path(sys.executable).resolve()==job.T.resolve()
assert len(os.sched_getaffinity(0))==1 and os.nice(0)==19
from PIL import Image
import numpy as np
sha,read,write=job.sha,job.read,job.write
PINS={**job.PINS,
    PLAN:'6420e8c5998704185c120fc01af93917548aae53dcd20c865f1b01228d358f50',
    REF/'manifest.json':'8bac0a54c015a5ac4adfb418668f316b9e18ec90bad7c90fa08d658565fe0479',
    SC/'ego_pose/000.txt':'434ee1e3d59890f0c35ad419bc5cae31981184c71367f2378297b337b21e568a',
    SC/'instances/instances_info.json':'e362703d1d320557e9283c60454149fe5cfd35f28a9989414f446447820393f5',
    ROSTER:'f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db',
    job.VENDOR/'models/nodes/rigid.py':'c5e7ccc9c0e78a6ccb68dd1d24a7541e93c91e88587c951b2e25dc3f414d2f10',
    job.VENDOR/'models/gaussians/vanilla.py':'9eb8ff8bd6699719d33a2c2d1d06fa99f7617a147423de3a47bed77fb19909a8',
    job.VENDOR/'models/gaussians/basics.py':'aaa8a50eb849b67571ebb0c0be9d9ddb5db0588235cae5009a3b2340d8979fdd'}
def space():
    job.space()
    assert J.resolve()==J and OUT.resolve()==OUT
    assert shutil.disk_usage(J).free>12_000_000_000
    assert job.C.resolve().name==job.CHECKPOINT+'.pt' and job.C.stat().st_size==2081105238

class Token:
    def __init__(self,*args,**kwargs):
        self.args=args
    def __setstate__(self,s):
        pass

class Metadata(pickle.Unpickler):
    def find_class(self,m,n):
        return collections.OrderedDict if (m,n)==('collections','OrderedDict') else Token
    def persistent_load(self,pid):
        return Token(pid)

def metadata():
    # The CPU pass reads only the pinned metadata, instance IDs and presence flags.
    with zipfile.ZipFile(job.C) as z:
        name,=[n for n in z.namelist() if n.endswith('/data.pkl')]
        assert z.getinfo(name).file_size<1_000_000
        buf=z.read(name)
        assert digest(buf)=='049b8b6670bf47756ddaaf9e1f9356a562da333c9e1555bf01050337cede491d'
        d=Metadata(io.BytesIO(buf)).load()
        assert d['schema']=='OmniRe.full_state.v1' and d['model']['step']==40000 and d['next_step']==40001
        assert set(d['model']['models'])==MODELS and d['config']['data']['pixel_source']['test_image_stride']==0
        def small(k,dt,shape):
            v=d['model']['models']['RigidNodes'][k]
            p=name.split('/')[0]+'/data/'+str(v.args[0].args[0][2])
            assert v.args[1]==0 and v.args[2]==shape and z.getinfo(p).file_size==np.prod(shape)*np.dtype(dt).itemsize
            a=np.frombuffer(z.read(p),dt).reshape(shape)
            assert a.strides==tuple(n*a.itemsize for n in v.args[3])
            return a
        fv=small('instances_fv','?',(199,16))
        ids=small('points_ids','<i8',(470270,1))
    assert set(np.unique(ids))==set(range(16))
    return d['roster']['RigidNodes'],ids,fv

def inventory():
    for path,pin in PINS.items():
        assert sha(path)==pin,path
    rows,_=job.cameras()
    ref=read(REF/'manifest.json')
    assert ref['status']=='PASS' and ref['cpu']==sha(job.CPU)
    assert all(ref[k]==v for k,v in job.binding(rows).items())
    assert {job.key(r) for r in rows}==set(ref['files'])
    cams={(r['raw'],r['camera']):r for r in rows}
    plan=read(PLAN)
    assert plan['schema']=='paired_edit_065.v1' and plan['grid']==[960,640] and plan['operations']==list(OPS)
    assert plan['bindings']['omni']==ref['checkpoint']==job.CHECKPOINT and plan['planned_per_model']==840
    assert plan['actor_views']==210 and len(plan['requests'])==14
    for k,p in [('frames',FRAMES),('anchors',I/'delete_plan.json'),('views',I/'runtime/views.json'),
                ('masks',I/'masks/manifest.json'),('script',PLAN.parent/'comparison_plan.py')]:
        assert sha(p)==plan['bindings'][k],k
    frames=read(FRAMES)
    assert [f['raw'] for f in frames]==list(range(199))
    ego=np.loadtxt(SC/'ego_pose/000.txt')
    T=np.asarray(read(job.P)['source_to_omni'])
    np.testing.assert_allclose(ego,frames[0]['T_world_from_ego'],atol=1e-10,rtol=0)
    np.testing.assert_allclose(T,np.linalg.inv(ego),atol=1e-10,rtol=0)
    np.testing.assert_allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-10,rtol=0)
    assert np.linalg.det(T[:3,:3])>0
    roster,ids,fv=metadata()
    instances=read(SC/'instances/instances_info.json')
    ours=read(ROSTER)
    nodes={item['model_instance']:item['true_instance'] for item in roster}
    assert len(roster)==len(set(nodes.values()))==16 and set(nodes)==set(range(16))
    data=[]
    actors={}
    for q in plan['requests']:
        actor=q['actor']
        j=q['omni_rigid_node']
        code=q['ours_owner']
        obj=instances[str(nodes[j])]
        assert actor=='a'+str(code-1) and actor not in actors and len(q['keys'])==15
        assert obj['class_name']=='Vehicle' and q['track']==obj['id']==ours[str(code)] and nodes[j]==q['omni_dataset_id']
        assert np.array_equal(np.flatnonzero(fv[:,j]),obj['frame_annotations']['frame_idx'])
        a=q['anchor']['raw']
        assert q['anchor']['code']==code
        obs,=[x for x in frames[a]['objects'] if x['track_id']==q['track']]
        y=obs['heading_vehicle']
        v=np.array(frames[a]['T_world_from_ego'])[:3,:3]@[-np.sin(y),np.cos(y),0.]
        v[2]=0.
        v*=.75/np.linalg.norm(v)
        deltas={}
        for op,d in [('left',v),('right',-v)]:
            req=np.asarray(q['offsets_world_m'][op])
            np.testing.assert_allclose(req,d,atol=1e-12,rtol=0)
            # A displacement is a vector: no origin translation, no I10 S1 scale or frame correction.
            dv=T[:3,:3]@req
            np.testing.assert_allclose(ego[:3,:3]@dv,req,atol=1e-12,rtol=0)
            deltas[op]=dv.tolist()
        actors[actor]=dict(track=q['track'],dataset_id=nodes[j],rigid_node=j,points=int(np.sum(ids==j)),
                           offsets_world_m=q['offsets_world_m'],offsets_model_m=deltas)
        assert actors[actor]['points']>0
        start=max(0,min(194,a-2))
        assert [(r['raw'],r['camera']) for r in q['keys']]==[(i,c) for i in range(start,start+5) for c in job.CAMS]
        for key in q['keys']:
            i,c=key['raw'],key['camera']
            assert fv[i,j] and any(x['track_id']==q['track'] for x in frames[i]['objects'])
            r=cams[i,c]
            np.testing.assert_allclose(T@r['T_source_world_from_camera'],r['T_omnire_from_camera'],atol=1e-9,rtol=0)
            u=ref['files'][job.key(r)]
            assert all(u[k]==r[k] for k in ('raw','camera','image_index','K','model_timestamp'))
            assert not u['legacy_front'] and (r['width'],r['height'])==(960,640)
            item=dict(actor=actor,raw=i,camera=c,reference=u['native'],reference_rgb=u['rgb'],
                      track=q['track'],rigid_node=j,points=actors[actor]['points'],mask_480=key['mask_480'])
            data.append((item,r))
    assert len(set((x['actor'],x['raw'],x['camera']) for x,r in data))==len(data)==210
    assert len(set(t['rigid_node'] for t in actors.values()))==len(set(t['track'] for t in actors.values()))==14
    assert len(set(job.key(r) for x,r in data))==186
    info=dict(schema='paired_edit_065.omni.v1',model='Omni40',step=40000,plan=sha(PLAN),script=sha(SRC),
              checkpoint=job.CHECKPOINT,source_manifest=sha(REF/'manifest.json'),operations=list(OPS),
              grid=[960,640],actor_views=210,unique_cameras=186,images=840,training_views=597,optimizer_updates=0,
              native_clock='raw/198',novel_view=True,physical=True,legacy_front=False,
              rgb='Frozen OmniRe forward including sky and its learned native affine. No external fitting.',
              separate_shadow_control=False,shadow='No standalone caster. Background and lighting stay as fitted.',
              translation='source_to_omni rotation only; rigid world means before SH, no rotation change',
              deletion='Remove all five Gaussian attributes of target rows before class concatenation and rasterization',
              source_to_omni_rotation=T[:3,:3].tolist(),actors=actors,rigid_total=len(ids),
              point_ids_sha256=digest(ids.tobytes()),validity_sha256=digest(fv.tobytes()),
              dependencies={str(k):v for k,v in PINS.items()},offline=sha(BASE/'omni_offline.py'))
    return info,data

@contextlib.contextmanager
def intervention(node,raw,actor,op):
    """Override only one forward on this instance. No parameter or buffer writes."""
    import torch
    assert not torch.is_grad_enabled() and op in OPS and not node.training
    assert 'transform_means' not in vars(node) and 'get_gaussians' not in vars(node)
    j=actor['rigid_node']
    take=node.point_ids[:,0]==j
    n=take.numel()
    assert int(take.sum())==actor['points']>0 and bool(node.instances_fv[raw,j])
    cache={k:getattr(node,k) for k in ('_gs_cache','filter_mask') if hasattr(node,k)}
    report={}
    old=node.get_gaussians
    transform=node.transform_means
    def confirm():
        assert not report and int(node.cur_frame)==raw and not node.in_test_set
    def remove(cam):
        confirm()
        values=old(cam)
        assert set(values)=={'_means','_opacities','_rgbs','_scales','_quats'}
        assert node.filter_mask.shape==(n,) and bool(node.filter_mask.all())
        assert all(a.shape[0]==n for a in values.values())
        assert bool((values['_opacities'][take]>0).any())
        keep=~take
        kept={k:v[keep] for k,v in values.items()}
        assert all(a.shape[0]==n-actor['points'] for a in kept.values())
        assert not bool((node.point_ids[keep,0]==j).any())
        report.update(removed=actor['points'],remaining=0)
        return kept
    def shift(means):
        confirm()
        before=transform(means)
        assert before.shape==(n,3)
        d=before.new_tensor(actor['offsets_model_m'][op])
        after=before.clone()
        after[take]=before[take]+d
        err=float(((after[take]-before[take])-d).abs().amax())
        assert err<5.e-5 and torch.equal(before[~take],after[~take]),err
        report.update(moved=actor['points'],max_axis_error_m=err,others_unchanged=True)
        return after
    key=None
    if op=='delete':
        key='get_gaussians'
        node.get_gaussians=remove
    if op in ('left','right'):
        key='transform_means'
        node.transform_means=shift
    try:
        yield report
        assert bool(report)==(key is not None)
    finally:
        if key:
            delattr(node,key)
        for name in ('_gs_cache','filter_mask'):
            if name in cache:
                setattr(node,name,cache[name])
            elif hasattr(node,name):
                delattr(node,name)
        assert node.get_gaussians==old and node.transform_means==transform

def self_test():
    # Dummy tensors exercise physical filtering, spherical-harmonic input ordering and rollback.
    import torch
    torch.set_num_threads(1)
    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.point_ids=torch.tensor([[1],[0],[1],[2]])
            self.instances_fv=torch.ones((3,3),dtype=torch.bool)
            self.cur_frame=1
            self.in_test_set=False
            self.x=torch.arange(12,dtype=torch.float32).view(4,3)
        def transform_means(self,x):
            return x
        def get_gaussians(self,cam):
            x=self.transform_means(self.x)
            self.filter_mask=torch.ones(4,dtype=torch.bool)
            self._gs_cache={'x':x}
            return dict(_means=x,_rgbs=x*2,_scales=x+1,_opacities=x[:,:1]+1,_quats=torch.ones(4,4))
    f=Fixture().eval()
    a=dict(rigid_node=1,points=2,offsets_model_m=dict(left=[.75,0,0],right=[-.75,0,0]))
    with torch.no_grad():
        orig=f.get_gaussians(None)
        cache=f._gs_cache
        for op in OPS:
            with intervention(f,1,a,op) as proof:
                gs=f.get_gaussians(None)
                if op=='delete':
                    assert all(torch.equal(v,orig[k][[1,3]]) for k,v in gs.items())
                else:
                    x=orig['_means'].clone()
                    if op!='identity':
                        x[[0,2]]+=x.new_tensor(a['offsets_model_m'][op])
                    assert torch.equal(gs['_means'],x) and torch.equal(gs['_rgbs'],2*x)
            assert f._gs_cache is cache
        for op in ('delete','left'):
            try:
                with intervention(f,1,a,op):
                    f.get_gaussians(None)
                    raise InterruptedError
            except InterruptedError:
                pass
            assert f._gs_cache is cache and 'get_gaussians' not in vars(f) and 'transform_means' not in vars(f)
        assert torch.equal(f.get_gaussians(None)['_means'],orig['_means'])
    assert not torch.cuda.is_initialized()

def source(x,r):
    p=REF/job.key(r)
    with Image.open(p) as im:
        assert im.mode=='RGB' and im.format=='PNG' and im.size==(960,640)
        image=np.array(im)
    assert sha(p)==x['reference'] and digest(image.tobytes())==x['reference_rgb']
    return image

def replay(rgb,ref):
    d=np.abs(rgb.astype(np.int16)-ref)
    audit=dict(peak=int(d.max()),mae=float(d.mean()),different_values=int(np.count_nonzero(d)))
    assert audit['peak']<=2 and audit['mae']<.001,audit
    return audit

def destination(x):
    path=OUT/x['actor']/f"{x['raw']:03}_{x['camera']}"
    assert path.resolve()==path
    return path

def validate_row(x,r):
    path=destination(x)
    row=read(path/'row.json')
    assert all(row[k]==v for k,v in x.items()) and row['plan']==PINS[PLAN] and row['script']==sha(SRC)
    assert row['restored'] and set(row['sha256'])==set(row['rgb'])==set(row['proof'])==set(OPS)
    assert {p.name for p in path.glob('*.png')}=={op+'.png' for op in OPS}
    for op in OPS:
        p=path/(op+'.png')
        assert p.resolve()==p
        h,pixels=job.image(p)
        assert (h,pixels)==(row['sha256'][op],row['rgb'][op])
        proof=row['proof'][op]
        assert proof['rigid_after']==470270-(x['points'] if op=='delete' else 0)
        if op=='delete':
            assert proof['remaining']==0 and proof['removed']==x['points']
        elif op!='identity':
            assert proof['moved']==x['points'] and proof['max_axis_error_m']<5.e-5 and proof['others_unchanged']
    with Image.open(path/'identity.png') as im:
        assert replay(np.asarray(im),source(x,r))==row['replay']
    return row

def summarize(rows):
    assert len(rows)==210
    return dict(identity_peak=max(r['replay']['peak'] for r in rows),identity_max_mae=max(r['replay']['mae'] for r in rows),
                exact_identity=sum(r['rgb']['identity']==r['reference_rgb'] for r in rows),
                edited_views_changed={op:sum(r['rgb'][op]!=r['rgb']['identity'] for r in rows) for op in OPS[1:]},
                restored_views=sum(r['restored'] for r in rows),
                max_move_axis_error_m=max(r['proof'][op]['max_axis_error_m'] for r in rows for op in OPS[2:]))

def verify(info,data):
    m=read(OUT/'manifest.json')
    assert all(m[k]==v for k,v in info.items()) and m['status']=='PASS' and m['cpu']==sha(OUT/'check.json')
    assert m['rows']==[validate_row(x,r) for x,r in data]
    assert summarize(m['rows'])==m['summary']
    print('VERIFIED',sha(OUT/'manifest.json'),m['summary'],flush=True)

def save_view(record,arrays):
    path=destination(record)
    assert not path.exists()
    path.parent.mkdir(exist_ok=True)
    assert path.parent.resolve()==path.parent
    staging=Path(tempfile.mkdtemp(dir=path.parent,prefix='.render-'))
    record.update(sha256={},rgb={})
    for op,image in arrays.items():
        p=staging/(op+'.png')
        Image.fromarray(image).save(p,format='PNG',compress_level=1)
        h,rgb=job.image(p)
        assert rgb==digest(image.tobytes())
        record['sha256'][op]=h
        record['rgb'][op]=rgb
    write(staging/'row.json',record)
    assert not path.exists()
    staging.rename(path)

def gpu(info,data):
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert os.environ.get('EXPECTED_BOOT')==boot and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    assert 'H35_LOCK' not in os.environ and 'Z_SCALE_LOCK' not in os.environ
    with job.SLOT.open('rb') as slot,(job.G/'render.lock').open('rb') as om:
        for lock in (slot,om):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'manifest.json').exists():
            return verify(info,data)
        start=time.monotonic()
        ident=job.idle()
        with tempfile.TemporaryDirectory(dir=OUT,prefix='.omni-') as tmp:
            old=job.runtime(Path(tmp))
            torch=old.torch
            cls,cfg,d=job.model(old)  # full file digest checked before deserializing
            assert set(d['model']['models'])==MODELS and d['roster']['RigidNodes']==metadata()[0]
            assert job.idle()==ident and torch.cuda.is_available() and torch.cuda.device_count()==1
            torch.cuda.set_per_process_memory_fraction(.35)
            torch.manual_seed(0)
            with torch.no_grad():
                trainer=cls(**cfg.trainer,num_timesteps=199,model_config=cfg.model,
                            num_train_images=597,num_full_images=597,test_set_indices=[],
                            scene_aabb=d['scene_aabb'],device=torch.device('cuda'))
                trainer.load_state_dict(old.device(d['model']),strict=True)
                trainer.set_eval()
                trainer.render_each_class=False
                assert not getattr(trainer,'optimizer',None) and not trainer.training
                del d
                node=trainer.models['RigidNodes']
                assert type(node).__name__=='RigidNodes' and Path(sys.modules[type(node).__module__].__file__)==job.VENDOR/'models/nodes/rigid.py'
                assert digest(node.point_ids.cpu().numpy().tobytes())==info['point_ids_sha256']
                assert digest(node.instances_fv.cpu().numpy().tobytes())==info['validity_sha256']
                def versions():
                    tensors=[v for mod in trainer.models.values() for v in mod.parameters()]
                    return [(id(v),v._version) for v in tensors+[node.point_ids,node.instances_fv]]
                ver=versions()
                def forward(r,actor,op):
                    raw=r['raw']
                    image,cam=old.inputs(r,raw,'native')
                    with intervention(node,raw,actor,op) as proof:
                        result=trainer(image,cam,novel_view=True)
                    assert int(trainer.cur_frame)==int(node.cur_frame)==raw and not trainer.in_test_set
                    assert all(bool(torch.isfinite(result[k]).all()) for k in ('rgb','opacity','depth'))
                    assert versions()==ver
                    proof['rigid_after']=int((trainer.pts_labels==int(trainer.gaussian_classes['RigidNodes'])).sum())
                    assert proof['rigid_after']==info['rigid_total']-(actor['points'] if op=='delete' else 0)
                    arr=(result['rgb'].cpu().clamp(0,1).numpy()*255).round().astype(np.uint8)
                    assert arr.shape==(640,960,3)
                    return arr,proof
                rows=[]
                fresh=0
                for idx,(x,r) in enumerate(data):
                    if idx%15==0:
                        space()
                        print('ACTOR',x['actor'],'COMPLETE',idx,'NEW',fresh,'SECONDS',round(time.monotonic()-start,2),flush=True)
                    if destination(x).exists():
                        rows.append(validate_row(x,r))
                        continue
                    actor=info['actors'][x['actor']]
                    target=source(x,r)
                    images,proofs={},{}
                    for op in OPS:
                        images[op],proofs[op]=forward(r,actor,op)
                        if op=='identity':
                            error=replay(images[op],target)
                    # Once per actor, prove that the edits leave a clean independent replay.
                    restore_probe=None
                    if idx%15==0:
                        again,_=forward(r,actor,'identity')
                        restore_probe=replay(again,images['identity'])
                    assert versions()==ver and not {'get_gaussians','transform_means'}.intersection(vars(node))
                    row=dict(x,proof=proofs,replay=error,restore_probe=restore_probe,restored=True,
                             plan=info['plan'],script=info['script'],gpu=ident,boot=boot)
                    save_view(row,images)
                    rows.append(row)
                    fresh+=1
                torch.cuda.synchronize()
                assert versions()==ver and len(rows)==210
                assert len([v for v in rows if v['restore_probe'] is not None])==14
                assert sha(SRC)==info['script'] and sha(PLAN)==info['plan'] and sha(REF/'manifest.json')==info['source_manifest']
                space()
                manifest=dict(info,status='PASS',rows=rows,summary=summarize(rows),cpu=sha(OUT/'check.json'),
                              gpu=ident,boot=boot,fresh_rows=fresh,peak_bytes=torch.cuda.max_memory_allocated(),
                              last_call_seconds=time.monotonic()-start)
                write(OUT/'manifest.json',manifest)
                print('EXPORTED',OUT,sha(OUT/'manifest.json'),manifest['summary'],flush=True)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    g=arg.add_mutually_exclusive_group(required=True)
    for op in ('check','gpu','verify'):
        g.add_argument('--'+op,action='store_true')
    a=arg.parse_args()
    space()
    info,data=inventory()
    check=dict(status='PASS_CPU',info=info,source_png_count=186,tested_hook_rollback=True,
               checkpoint_scope='Small metadata, validity and point IDs only. Full SHA required on GPU.',
               rendered=0,cuda_initialized=False)
    if a.check:
        assert os.environ['CUDA_VISIBLE_DEVICES']==''
        self_test()
        seen=set()
        for x,r in data:
            if job.key(r) not in seen:
                source(x,r)
                seen.add(job.key(r))
        assert len(seen)==186
        assert sha(job.O/'metric_cache/hub/checkpoints/alexnet-owt-7be5be79.pth')=='7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'
        assert job.SLOT.is_file() and (job.G/'render.lock').is_file()
        space()
        OUT.mkdir(exist_ok=True,parents=True)
        write(OUT/'check.json',check)
        print('CPU_PASS',len(info['actors']),len(data),len(seen),len(data)*len(OPS),sha(OUT/'check.json'),flush=True)
    else:
        assert read(OUT/'check.json')==check
        if a.verify:
            return verify(info,data)
        gpu(info,data)

if __name__=='__main__':
    main()
