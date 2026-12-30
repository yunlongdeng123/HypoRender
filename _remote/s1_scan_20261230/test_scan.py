"""CPU parity and differentiation of exactly the generated classes. No GPU or rasterizer."""
import sys,os,math,json,hashlib,ast,resource,shutil
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import contextmanager
from collections import Counter
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'s1_robust_20261230')]
import scan_clock as sc
from scan_clock import BASE,CAMS,sha
A=sc.W/'s1_scan_20261230/scan'
os.environ['TMPDIR']=str(A)
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
assert __debug__ and min(shutil.disk_usage(x).free for x in ('/',A))>10**10
import timing_evidence as ev
from timing_evidence import clock,np,read,fl,norm
from scipy.spatial.transform import Rotation
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
target=D/'scan_test.json'
source=(BASE/'base_code/editable_models.py').read_text()
render=(BASE/'code/rendering.py').read_text()
new=sc.patch(source)
render2=sc.patch_rendering(render)
def classes(src):
    # Extract production TrackBank plus its quaternion helper. Only replace CUDA allocations.
    compile(src,'patch','exec')
    mod=ast.parse(src)
    mod.body=[x for x in mod.body if getattr(x,'name',None) in ['TrackBank','qmul']]
    assert len(mod.body)==2
    for node in ast.walk(mod):
        if isinstance(node,ast.Constant) and node.value=='cuda':node.value='cpu'
    ns=dict(globals(),__file__=str(A/'editable_models.py'))
    exec(compile(mod,'TrackBank','exec'),ns)
    return ns['TrackBank']
def renderer(bank):
    compile(render2,'patched_rendering','exec')
    c=next(x for x in ast.parse(render2).body if getattr(x,'name',None)=='FullRenderer')
    c.body=[x for x in c.body if getattr(x,'name',None) in ('translated_actor','_factor')]
    ns=dict(globals(),historical_front=lambda c:c.legacy_front)
    exec(compile(ast.Module(body=[c],type_ignores=[]),'renderer','exec'),ns)
    r=ns['FullRenderer']()
    r.bank=bank;r.scale=bank.scale
    r.shadow=NS(factor=lambda x,p,q,dims,av,delete:p)
    return r
def same(x,y):
    assert all(torch.equal(a,b) for a,b in zip(x,y))
def test():
    pin=sc.prepare(A/'scan_inputs.json')
    cfg=NS(**read(BASE/'config_C.json'))
    old=classes(source)(cfg)
    bank=classes(new)(cfg)
    state=old.state_dict()
    assert list(state)==list(bank.state_dict())
    same(state.values(),bank.state_dict().values())
    assert list(dict(old.named_parameters()))==list(dict(bank.named_parameters()))==['residual']
    bank.load_state_dict(state,strict=True)
    views={(v['raw'],v['camera']):v for v in read(BASE/'views.json')}
    def cam(i,k):
        return NS(raw=i,camera_name=CAMS[k],legacy_front=False,timestamp=views[i,CAMS[k]]['model_timestamp'])
    timeline=read(BASE/'inputs/explicit_timeline.json')['frames']
    def native(i):
        return NS(raw=i,camera_name=CAMS[0],legacy_front=True,timestamp=timeline[i]['model_time'])
    rng=np.random.default_rng(987)
    z=torch.tensor(rng.standard_normal(tuple(bank.residual.shape))*.3,dtype=torch.float32)
    with torch.no_grad():
        old.residual.copy_(z);bank.residual.copy_(z)
        for enabled in [False,True]:
            old.enabled_residual=bank.enabled_residual=enabled
            for i in range(199):
                c=native(i)
                same(old.pose_for(c),bank.pose_for(c))
                same(old.base_pose_for(c),bank.base_pose_for(c))
                same(old.pose_for(c,-1.98+.02*i),bank.pose_for(c,-1.98+.02*i))
                lo=max(-1.98,c.timestamp-.01);hi=min(1.98,c.timestamp+.01)
                vel=(old.pose_for(c,hi)[0]-old.pose_for(c,lo)[0])/max(hi-lo,1.e-6)
                assert torch.equal(vel,bank.velocity_for(c))
    print('native and state parity',flush=True)
    # Hardware-independent fp64 comparison using the original Waymo vehicle centers.
    T=bank.transform;inv=np.linalg.inv(T);dz=np.asarray(read(BASE/'inputs/s1_dz.json')['dz_m'])
    roster=read(BASE/'evidence/actor_roster.json')
    ids={roster[str(k)]:j for j,k in enumerate(bank.actor_ids)}
    data=read(sc.FRAMES)
    tracks=[{} for _ in ids]
    for i,f in enumerate(data):
        for o in f['objects']:
            if o['track_id'] not in ids:continue
            v=np.asarray(o['center_vehicle']);p=clock.world(np.asarray(f['T_world_from_ego']),v)
            tracks[ids[o['track_id']]][i]=(f['timestamp_us'],clock.scan(v),p)
    positions={};counts=Counter();err=Counter()
    def check(name,e,lim):
        if not 0<=e<lim:raise AssertionError((name,e,lim))
        err[name]=max(float(e),err[name])
    with torch.no_grad():
        for (i,name),v in views.items():
            c=cam(i,CAMS.index(name))
            pp,qq,av=bank.pose_for(c)
            same((pp,qq,av),bank.pose_for(c,c.timestamp))
            p,q=bank.base_pose_for(c)
            vel=bank.velocity_for(c)
            assert torch.equal(av,old.available[i]) and torch.isfinite(vel).all()
            positions[i,name]=p.numpy().astype(float)@inv[:3,:3].T+inv[:3,3]-[0,0,dz[i]]
            t=v['timestamp_s']-v['frame_timestamp_us']*1.e-6
            for j,tr in enumerate(tracks):
                if i not in tr:
                    counts['absent']+=1
                    assert not av[j] and not vel[j].any()
                    continue
                a,b=bank._scan_indices[i,CAMS.index(name),j].tolist()
                try:
                    k,w=ev.segment(i,t,tr)
                    counts['forward' if k>i else 'backward']+=1
                except ev.Unsupported:
                    k,w=i,0.
                    counts['held_boundary' if i in (0,198) else 'held_no_neighbor']+=1
                assert (a,b)==(i,k)
                sta,sa,pa=tr[i];stb,sb,pb=tr[k]
                pred=pa+(pb-pa)*w
                check('position_m',norm(positions[i,name][j]-pred),.0001)
                qa,qb=bank.base_quaternions[[i,k],j].numpy().astype(float)
                assert qa@qb>=0
                q0=qa*(1-w)+qb*w;q0/=norm(q0)
                ra,rb=z[[i,k],j].numpy().astype(float)
                r=np.tanh(ra*(1-w)+rb*w)
                q1=Rotation.from_quat(q0[[1,2,3,0]])*Rotation.from_quat(np.r_[r[3:]*(math.radians(cfg.editable_pose_rotation_bound_deg)/2),1.])
                check('rotation_deg',math.degrees((q1.inv()*Rotation.from_quat(qq[j].numpy()[[1,2,3,0]])).magnitude()),.0001)
                check('base_q',norm(q[j].numpy()-q0),.000001)
                bound=cfg.editable_pose_translation_bound_m
                check('residual_m',norm((pp[j]-p[j]).numpy()/bank.scale-r[:3]*bound),.0001)
                ds=(stb-sta)*1.e-6+sb-sa
                dv=(T[:3,:3]@(pb-pa)/bank.scale+bound*(1-r[:3]**2)*(rb[:3]-ra[:3]))/ds if k!=i else np.zeros(3)
                check('velocity_mps',norm(vel[j].numpy()*.2/bank.scale-dv),.002)
    print('all cameras',counts,err,flush=True)
    # Check finite differences and nonzero gradients on both samples only.
    c=cam(73,0);j=bank.index[12];n=int(bank._scan_indices[73,0,j,1])
    assert n==74
    p,q,_=bank.pose_for(c)
    small=1.e-4
    pa=bank.pose_for(c,c.timestamp-small)[0]
    pb=bank.pose_for(c,c.timestamp+small)[0]
    check('finite_velocity_mps',float(torch.linalg.vector_norm(((pb-pa)/(2*small)-bank.velocity_for(c))[j]).detach())*.2/bank.scale,.03)
    (p[j].sum()+q[j].sum()+.01*bank.velocity_for(c)[j].sum()).backward()
    g=bank.residual.grad
    assert torch.isfinite(g).all() and torch.all(g[[73,n],j]!=0) and int(g.count_nonzero())==12
    # Exercise the actual translated_actor and shadow factor dispatch, including restoration.
    rr=renderer(bank)
    with torch.no_grad():
        for cam0 in (native(73),cam(73,0),cam(73,1),cam(198,2)):
            before=bank.pose_for(cam0)
            vel=bank.velocity_for(cam0)
            with rr.translated_actor(12,[.2,.1,-.1]):
                x,y,av=bank.pose_for(cam0)
                shift=torch.zeros_like(x);shift[j]=x.new_tensor([.2,.1,-.1])*bank.scale
                torch.testing.assert_close(x,before[0]+shift,rtol=0,atol=2e-7)
                assert torch.equal(y,before[1]) and torch.equal(av,before[2])
                torch.testing.assert_close(rr._factor(None,cam0),x,rtol=0,atol=2.e-7)
                torch.testing.assert_close(bank.velocity_for(cam0),vel,rtol=1.e-4,atol=1.e-5)
            same(before,bank.pose_for(cam0))
    # Synthetic missing run, isolated sample, irregular gap, before/after endpoints.
    mock=NS(_scan_start=[0,100000,200000,360000],_scan_offset=[[.05],[None],[.05],[.05]])
    for i,dt in ((0,.07),(1,.05),(2,.03),(2,.07),(3,.02),(0,-1.)):
        assert type(bank)._scan_plan(mock,i,dt)==[(i,i,0.,0.)]
    print('grad and edit parity',flush=True)
    sync=reference(positions,tracks,ids,views)
    return dict(schema='scan-clock.cpu.v1',sha=dict(source=sha(Path(sc.__file__).read_bytes()),test=sha(Path(__file__).read_bytes()),
        original=sc.MODEL,patched=sha(new.encode()),render=sha(render2.encode()),scan_inputs=pin,timing=sha((ev.HERE/'timing_evidence.json').read_bytes())),
        counts=counts,max_abs_error={k:float(v) for k,v in err.items()},enabled_modes=2,legacy_front_views=199,physical_views=597,
        trainable=['residual'],shape=list(g.shape),strict_state_dict=True,case='a11/raw073/FRONT',gradient_nonzero=int(g.count_nonzero()),
        edited_shadow_dispatch=4,missing_tests=6,reference=sync,torch=torch.__version__,
        limitations='CPU TrackBank via AST with CPU allocations. Renderer edit and shadow dispatch checked with position probe. No raster, optimization or GPU.')
def reference(positions,tracks,ids,views):
    # Sync labels supplied only here as a reference, not to prepare(), patch() or TrackBank.
    doc=read(ev.HERE/'timing_evidence.json')
    assert sha((ev.HERE/'timing_evidence.json').read_bytes())=='ccf0da5e37d363be72b4ca170fd42cb779015445191c9c913c423e034c12a25f'
    actor_ids=read(BASE/'config_C.json')['dynamic_actor_ids']
    rows=[]
    for i,f in clock.records(*clock.SOURCES['065']):
        images={im.name:im for im in f.images}
        cams={ev.CAM[c.name-1]:clock.Sensor(c,images[c.name],f.timestamp_micros*1.e-6) for c in f.context.camera_calibrations if c.name<=3}
        for o in f.laser_labels:
            if o.id not in ids:continue
            j=ids[o.id];tag='a'+str(actor_ids[j]-1)
            name=o.most_visible_camera_name;tr=tracks[j]
            if tag not in doc['common'] or name not in cams or i+1 not in tr or not o.HasField('camera_synced_box'):continue
            s=cams[name]
            x=clock.center(o.camera_synced_box)
            t,z,uv=s.observed(x)
            if not (z>0 and 0<=uv[0]+.5<s.c.width and 0<=uv[1]+.5<s.c.height):continue
            try:
                ev.segment(i,s.t,tr);ev.segment(i,t,tr)
                ev.segment(i,ev.solve(i,tr,s),tr)
            except ev.Unsupported:continue
            ego,org=s.ego(t);ref=ego@x+org
            pred=positions[i,'CAM_'+name][j]
            K=np.diag([.5,.5,1.])@s.K
            pix=norm(ev.project(ev.compose(s,s.t),K,pred)-ev.project(ev.compose(s,t),K,ref))
            rows.append((name,math.hypot(o.metadata.speed_x,o.metadata.speed_y)>=4,norm(pred-ref)*100,pix))
    out={}
    for mode,flag in [('all',None),('fast',True),('slow',False)]:
        out[mode]={}
        for cam in ['all']+ev.CAM:
            a=[r[2:] for r in rows if (flag is None or flag==r[1]) and (cam=='all' or cam==r[0])]
            q=doc['paired'][mode][cam]
            assert len(a)==q['n']
            d=dict(n=len(a))
            if a:
                for k,m in zip(['world_cm','pixel_960'],np.mean(a,axis=0)):
                    assert abs(m-q[k]['scan_pose']['mean'])<.003
                    d[k]=fl(m)
            out[mode][cam]=d
    return out
if __name__=='__main__':
    assert sys.argv[1:] in (['--write'],['--verify'])
    result=test()
    data=(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if sys.argv[1]=='--write' and not target.exists():
        with target.open('xb') as f:f.write(data)
    assert target.read_bytes()==data
    print('PASS',sha(data),len(data),result['reference']['all']['all'],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)

