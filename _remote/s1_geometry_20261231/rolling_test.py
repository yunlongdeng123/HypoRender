"""CPU conformance of the exact training code before optimizer updates."""
import os,sys,ast,json,hashlib,shutil,math
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import contextmanager
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'s1_robust_20261230')]
import rolling_build as build
from rolling_build import W,S,OUT,sha
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and min(shutil.disk_usage(p).free for p in ('/',OUT))>10**10
import timing_evidence as ev
from timing_evidence import clock,np,read,compose,project
import torch
import torch.nn.functional as F
from torch import nn
from scipy.spatial.transform import Rotation
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def load():
    runtime=dict(build.runtime())
    engine=runtime['base_code/rolling_sensor.py']
    d={'__file__':str(OUT/'rolling_sensor.py')}
    exec(compile(engine,'rolling_sensor.py','exec'),d)
    code=S/'base_code/editable_models.py'
    body=ast.parse(code.read_text())
    body.body=[x for x in body.body if getattr(x,'name',None) in ('qmul','TrackBank')]
    for node in ast.walk(body):
        if isinstance(node,ast.Constant) and node.value=='cuda':node.value='cpu'
    scope=dict(globals(),__file__=str(code))
    exec(compile(body,str(code),'exec'),scope)
    bank=scope['TrackBank'](NS(**read(S/'config_C.json')))
    rb=next(x for x in ast.parse(runtime['code/rendering.py']).body if getattr(x,'name',None)=='FullRenderer')
    rb.body=[n for n in rb.body if getattr(n,'name',None)=='translated_actor']
    exec(compile(ast.Module(body=[rb],type_ignores=[]),'runtime','exec'),scope)
    bundle=scope['FullRenderer']()
    bundle.bank=bank
    bundle.scale=bank.scale
    bundle.handoff=None
    bundle.dynamic=NS(_actor_id=torch.as_tensor(bank.actor_ids))
    bundle.rolling=d['Rolling'](bank)
    return bundle,NS(**d),{k:sha(v) for k,v in runtime.items()}


def stats(x):
    a=np.array(x)
    assert len(a) and np.isfinite(a).all()
    return dict(n=len(a),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.percentile(a,95)),max=float(a.max()))


def static(b,m):
    src=W/'s1_robust_20261230/ray_inputs.npz'
    assert sha(src.read_bytes())==read(HERE.parent/'s1_robust_20261230/ray_test.json')['sources'][src.name]
    with np.load(src) as u:
        rec=u['records'];x=torch.tensor(u['inputs'],dtype=torch.float32);p=torch.tensor(u['params'],dtype=torch.float32)
    assert len(rec)==232 and len(x)==30056
    groups={}
    for i,tag,cid,a,z,_ in rec.astype(int):
        sensor=b.rolling.rows[i,'CAM_'+clock.FRONT[cid-1]]
        key='a%d_%s'%(tag-1,clock.FRONT[cid-1])
        case=groups.setdefault(key,dict(mid=[],rolling=[],corner=[],ms=[]))
        pos=x[a:z,:3]*b.scale
        K=p[x[a:z,5].long(),6:10]
        emit=lambda q:(q[:,:2]/q[:,2:]*K[:,:2]+K[:,2:])*.5
        truth=x[a:z,3:5]
        q,t=m.solve(pos,None,sensor,b.scale,False)
        residual=(t-m.offset(q,sensor,.05*b.scale)).abs().flatten()
        case['mid'].extend(torch.norm(emit(pos)-truth,dim=1).tolist())
        case['rolling'].extend(torch.norm(emit(q)-truth,dim=1).tolist())
        case['corner'].extend(residual.tolist())
        if tag==4 and i==79:case['ms']=stats(1e3*t.flatten().numpy())
    return {k:dict(central_px=stats(v['mid']),rolling_px=stats(v['rolling']),fixed_point_s=stats(v['corner']),a3_079_ms=v['ms']) for k,v in groups.items()}


def view(i,name,pose,t,native):
    V=torch.tensor(np.linalg.inv(pose).T,dtype=torch.float32)
    return NS(raw=i,camera_name=name,timestamp=t,legacy_front=native,world_view_transform=V,camera_center=torch.tensor(pose[:3,3],dtype=torch.float32))


def project_states(bundle,cam):
    proxy,s=bundle.rolling.proxy(cam)
    bank=bundle.bank
    p,_,av=bank.pose_for(proxy)
    v=bank.velocity_for(proxy)
    x=p[:,:1].new_ones((len(p),1))
    state=dict(means3D=p,mask=av,features=torch.cat([x,v,x,x],1))
    st,dy=bundle.rolling.project(bundle,cam,proxy,s,state,state)
    assert torch.equal(dy['mask'],av) and dy['features'].shape==state['features'].shape
    assert torch.isfinite(st['means3D']).all() and torch.isfinite(dy['features']).all()
    C=cam.world_view_transform
    def optical(x):return x@C[:3,:3]+C[3,:3]
    torch.testing.assert_close(optical(dy['means3D'])[:,2],dy['features'][:,-2],rtol=0,atol=2.e-6)
    return optical(dy['means3D']),optical(p)


def gradient(b,m):
    sensor=b.rolling.rows[79,'CAM_FRONT']
    x=torch.tensor([[.2,.02,.7],[-.14,.02,.4]],dtype=torch.float64,requires_grad=True)
    v=torch.tensor([[-.05,.008,.002],[.025,-.01,.1]],dtype=torch.float64,requires_grad=True)
    rig=dict(sensor,twist=sensor['twist'].double())
    for native in [True,False]:
        assert torch.autograd.gradcheck(lambda a,c:m.solve(a,c,rig,b.scale,native)[0],(x,v),eps=1e-6,atol=1e-5,rtol=1e-4)
    zero=dict(rig,wait=0.,duration=0.)
    torch.testing.assert_close(m.solve(x,v,zero,b.scale,False)[0],x)
    bank=b.bank
    bank.enabled_residual=True
    pose=np.array(sensor['c2w'])
    cam=view(79,'CAM_FRONT',pose,sensor['t'],False)
    j=bank.index[4]
    p=project_states(b,cam)[0]
    delta=torch.tensor([0.,.75,0.])
    with b.translated_actor(4,delta):
        moved=project_states(b,cam)[0]
        before=bank.pose_for(cam)[0]
    gap=before-bank.pose_for(cam)[0]
    torch.testing.assert_close(gap[j],delta*b.scale)
    diff=torch.norm(moved-p,dim=1)
    assert (diff>0).sum()==1 and diff[j]>.6*b.scale
    assert torch.equal(p,project_states(b,cam)[0])
    rng=np.random.default_rng(77)
    with torch.no_grad():
        bank.residual.copy_(torch.tensor(rng.normal(size=bank.residual.shape)*.2))
    p=project_states(b,cam)[0]
    loss=(p[j,:2]/p[j,2]).sum()
    grad,=torch.autograd.grad(loss,bank.residual)
    assert torch.isfinite(grad).all() and grad.abs().sum()>0
    # Quaternion derivative is checked against a physical-time finite difference.
    dt=.0002
    poses=[bank.pose_for(cam,cam.timestamp+z*.2)[1].detach().numpy() for z in (-dt,dt)]
    lo,hi=[Rotation.from_quat(q[:,[1,2,3,0]]) for q in poses]
    numerical=(hi*lo.inv()).as_rotvec()/(2*dt)
    actual=m.angular(bank,cam,None).detach().numpy()
    err=np.max(np.abs(actual-numerical))
    assert err<.002,err
    bank.enabled_residual=False
    return dict(gradcheck=['xyz','velocity','native','physical','zero_duration','edited_actor_only'],translation_grad_l1=float(grad.abs().sum()),spin_max_error_rad_s=float(err))


@torch.no_grad()
def synced(b,m):
    bank=b.bank
    T=bank.transform
    roster=read(S/'evidence/actor_roster.json')
    common=read(HERE.parent/'s1_robust_20261230/timing_evidence.json')['common']
    data=read(W/'s1_multiview_a9_20261204/data/frames.json')
    aliases={roster[str(int(a[1:])+1)]:int(a[1:])+1 for a in common}
    tracks={a:{} for a in aliases.values()}
    rows=[]
    for i,frame in enumerate(data):
        for o in frame['objects']:
            if o['track_id'] not in aliases:continue
            j=aliases[o['track_id']]
            xyz=clock.world(np.array(frame['T_world_from_ego']),np.array(o['center_vehicle']))
            tracks[j][i]=(int(frame['timestamp_us']),ev.sample_offset(o['center_vehicle']),xyz)
    views=0
    for i,f in clock.records(*clock.SOURCES['065']):
        bycam={}
        for c in f.context.camera_calibrations:
            if c.name>3:continue
            im,=[e for e in f.images if e.name==c.name]
            k=clock.FRONT[c.name-1]
            rawname='CAM_'+k
            s=clock.Sensor(c,im,f.timestamp_micros*1.e-6)
            sensor=b.rolling.rows[i,rawname]
            cam=view(i,rawname,np.array(sensor['c2w']),sensor['t'],False)
            q,p=project_states(b,cam)
            native=None
            if k=='FRONT':
                _,extr=ev.read_named_camera_calibration(S/f'inputs/calib/0065{i:03}.txt',[0])
                pose=T@np.loadtxt(S/f'inputs/pose/0065{i:03}.txt')@np.linalg.inv(extr[0])
                pose[:3,:3]/=b.scale
                nativecam=view(i,rawname,pose,-1.98+i*.02,True)
                native=project_states(b,nativecam)[0].numpy()
                assert nativecam.legacy_front and nativecam.timestamp==-1.98+i*.02
            bycam[k]=s,p.numpy(),q.numpy(),native
            views+=1
        for o in f.laser_labels:
            if o.id not in aliases or o.most_visible_camera_name not in bycam:continue
            if not (o.HasField('camera_synced_box') and o.camera_synced_box.length>0 and o.metadata.HasField('speed_x') and o.metadata.HasField('speed_y')):continue
            s,p,q,native=bycam[o.most_visible_camera_name]
            a=aliases[o.id]
            j=bank.index[a]
            t,z,uv=s.observed(clock.center(o.camera_synced_box))
            if not (z>0 and 0<=uv[0]+.5<s.c.width and 0<=uv[1]+.5<s.c.height):continue
            track=tracks[a]
            if i+1 not in track or abs(track[i+1][0]-track[i][0]-100000)>5000:continue
            K2=np.diag([.5,.5,1.])@s.K
            try:
                r,x=s.ego(t)
                target=project(compose(s,t),K2,r@clock.center(o.camera_synced_box)+x)
                ev.interpolate(i,s.t,track);ev.interpolate(i,t,track)
                solved=ev.solve(i,track,s)
                exact=project(compose(s,solved),K2,ev.interpolate(i,solved,track))
            except ev.Unsupported:continue
            def uv2(x):return (K2@x[j])[:2]/x[j,2]
            err=lambda x:float(np.linalg.norm(x-target))
            native_px=None if native is None else float(np.linalg.norm(uv2(native)-uv*.5))
            speed=math.hypot(o.metadata.speed_x,o.metadata.speed_y)
            rows.append(dict(actor=a-1,fast=speed>=4.,mid=err(uv2(p)),rolling=err(uv2(q)),native=native_px,approximation=float(np.linalg.norm(uv2(q)-exact))))
    assert views==597 and len(rows)==1929 and sum(r['fast'] for r in rows)==542
    def summary(items):
        return {key:stats([r[key] for r in items if r[key] is not None]) for key in ['mid','rolling','native','approximation']}
    return dict(views=views,all=summary(rows),fast=summary([r for r in rows if r['fast']]),a3=summary([r for r in rows if r['actor']==3]))


def run():
    b,m,h=load()
    still=static(b,m)
    print(still,flush=True)
    grad=gradient(b,m)
    print(grad,flush=True)
    pooled=synced(b,m)
    print(pooled,flush=True)
    result=dict(runtime=h,sha=sha(Path(__file__).read_bytes()),shared_lidar=still,gradient=grad,synced=pooled,
        protocol='CPU before optimization. Frozen scan bank without learned residuals. Shared low-speed rays for a3/a7 and matching prior support for synchronized centers. No RGB registration, no rasterizer. Mid uses camera pose_timestamp. Native errors use the distorted front target. Approximation measures delta to an independently iterated continuous track and ego projection in 960 px coordinates.')
    data=(json.dumps(result,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()
    p=OUT/'rolling_test.json'
    if sys.argv[1:]==['--verify']:assert p.read_bytes()==data
    else:
        assert not sys.argv[1:]
        if p.exists():assert p.read_bytes()==data
        else:
            with p.open('xb') as f:f.write(data)


if __name__=='__main__':run()
