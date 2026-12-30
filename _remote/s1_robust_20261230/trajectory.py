"""CPU-only audit of the observed TrackBank correction. Only metadata and small pose tensors are materialised.
Legacy gzip torch.save is not mmap-capable. Decode inert tensor descriptors and stream past all other storages.
"""
import os,sys,hashlib,io,gzip,pickle,json,resource,shutil,math
from collections import OrderedDict
from pathlib import Path
if not __debug__:raise RuntimeError('assertions required')
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
if os.nice(0)<19:os.nice(19-os.nice(0))
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
W=Path('/root/autodl-tmp/_wsjob')
N=W/'s1_identity_20261230'
R=N/'runtime'
FIT=N/'fit1'
CAMS=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
FRAME=W/'s1_multiview_a9_20261204/data/frames.json'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def budget():
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    free=min(shutil.disk_usage(p).free for p in ('/',HERE,N))
    assert free>1e10 and rss<500_000_000
    return dict(rss=rss,free=free)
class Stub:
    def __init__(self,*args):pass
    def __setstate__(self,obj):pass
class Ref:
    def __init__(self,storage,offset,size,strides,*unused):
        self.key=storage;self.offset=offset;self.shape=size;self.strides=strides
TYPES={'FloatStorage':'<f4','LongStorage':'<i8','BoolStorage':'?','ByteStorage':'u1','IntStorage':'<i4'}
class Inert(pickle.Unpickler):
    def find_class(self,mod,name):
        if mod=='torch' and name in TYPES:return TYPES[name]
        if (mod,name)==('collections','OrderedDict'):return OrderedDict
        if (mod,name)==('torch._utils','_rebuild_tensor_v2'):return Ref
        if (mod,name) in {('numpy','dtype'),('numpy','ndarray'),('numpy.core.multiarray','_reconstruct'),
                          ('numpy.core.multiarray','scalar'),('_codecs','encode')}:return Stub
        raise ValueError((mod,name))
    def persistent_load(self,record):
        typ,kind,key,loc,n,view=record
        assert typ=='storage' and loc=='cpu' and view is None and isinstance(n,int) and n>=0
        assert self.stores.setdefault(key,(kind,n))==(kind,n)
        return key
def decode(p):
    def one():
        u=Inert(f);u.stores=stores;return u.load()
    stores={}
    with gzip.open(p,'rb') as f:
        magic,version,header,state,order=[one() for _ in range(5)]
        assert magic==0x1950a86a20f9469cfc6c and version==1001 and header['little_endian']
        assert set(stores)==set(order) and len(stores)==len(order)
        assert state['step']==10000 and state['method']=='SH' and state['schema']=='scratch_layers.complete.v1'
        assert state['protocol_sha256']==sha(R/'protocol.json')
        for key in ['base_code/editable_models.py','code/checkpoint.py','code/train.py']:
            assert state['source_sha256'][key]==sha(R/key)
        bank=state['bank']
        names=['residual','base_positions','base_quaternions','available','reliable_body','half_dims']
        refs={bank[name].key:(name,bank[name]) for name in names}
        opt=state['pose_optimizer']
        assert len(opt['state'])==1
        step,=opt['state'].values()
        if isinstance(step['step'],Ref):refs[step['step'].key]=('n_updates',step['step'])
        result={}
        for k in order:
            kind,n=stores[k]
            assert n==int.from_bytes(f.read(8),'little')
            remaining=n*np.dtype(kind).itemsize
            if k in refs:
                name,ref=refs[k]
                assert ref.offset==0 and math.prod(ref.shape)==n and remaining<=100000
                a=np.frombuffer(f.read(remaining),kind).reshape(ref.shape)
                assert a.flags.c_contiguous and tuple(d//a.itemsize for d in a.strides)==tuple(ref.strides)
                result[name]=a
                if len(result)==len(refs):break
            else:
                while remaining:
                    chunk=min(1<<20,remaining)
                    assert len(f.read(chunk))==chunk
                    remaining-=chunk
        assert len(result)==len(refs)
        result.setdefault('n_updates',step['step'])
        return result
def get_bank():
    ck=FIT/'10000/complete_010000.pt'
    meta=read(ck.with_suffix('.pt.json'))
    assert meta['bytes']==ck.stat().st_size
    assert meta['sha256']==read(N/'handoff_verified.json')['checkpoint']==read(N/'F10/manifest.json')['checkpoint']==sha(ck)
    return meta['sha256'],decode(ck)

def fl(x):return round(float(x),6)
def norm(x):return np.linalg.norm(x,axis=-1)
def summary(x):
    v=np.asarray(x,dtype=float)
    if not v.size:return {'n':0}
    assert np.isfinite(v).all()
    return dict(n=int(v.size),median=fl(np.median(v)),p95=fl(np.percentile(v,95)),maximum=fl(v.max()))
def relative_angle(a,b):
    return np.rad2deg(2*np.arccos(np.clip(np.abs((a*b).sum(axis=-1)),0,1)))
def analyse():
    cfg=read(R/'config_C.json');act=cfg['dynamic_actor_ids']
    roster=read(R/'evidence/actor_roster.json')
    assert len(act)==len(set(act))==16
    T=np.loadtxt(R/'inputs/transform_matrix.txt');scale=np.linalg.norm(T[:3,0]);basis=T[:3,:3]/scale
    np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1e-8)
    offs=read(R/'inputs/s1_dz.json');dz=np.asarray(offs['dz_m'])
    np.testing.assert_allclose(dz[:,None]*T[:3,2],offs['delta_model'],atol=1e-12)
    objects=Path(cfg['editable_observations'])/'observations'
    frames=read(FRAME)
    timeline=read(R/'inputs/explicit_timeline.json')['frames']
    assert len(frames)==len(timeline)==199
    assert sha(R/'views.json')==read(N/'F10/manifest.json')['views_sha']
    views={(v['raw'],v['camera']):v for v in read(R/'views.json')}
    rawcams={(v['raw'],v['camera']):v for v in read(FRAME.parent/'views.json')}
    assert set(views)==set(rawcams) and len(views)==597
    coverage=read(N/'masks/coverage.json')
    assert sha(N/'masks/coverage.json')==read(HERE.parent/'s1_identity_20261230/mask_quality.json')['bindings']['coverage.json']
    ck,bank=get_bank()
    print('bank',ck,'extracted',budget(),flush=True)
    av=bank['available'];res=bank['residual'].astype('f8')
    assert res.shape==(199,16,6) and np.isfinite(res).all()
    assert int(bank['n_updates'])==10000-cfg['editable_freeze_pose_until']
    # Convert distances back to metric frame; the bank uses normalized world axes.
    bound=cfg['editable_pose_translation_bound_m']
    angle=cfg['editable_pose_rotation_bound_deg']
    def unpack(x):
        z=np.tanh(x)
        delta=(z[...,:3]*bound)@basis
        q=np.concatenate([z[...,3:]*math.radians(angle)*.5,np.ones_like(z[...,:1])],axis=-1)
        return delta,q/norm(q)[...,None]
    z=np.tanh(res);dw,q=unpack(res)
    ang=np.rad2deg(2*np.arctan2(norm(q[...,:3]),q[...,3]))
    xyz=np.full_like(dw,np.nan);observed=np.zeros_like(av)
    times=np.array([f['timestamp_us'] for f in frames],dtype=np.int64)
    aligned=0;annot_err=rot_err=0.;obs_hash=hashlib.sha256()
    for i,frame in enumerate(frames):
        record=objects/f'{i:03}.json'
        obs=read(record);obs_hash.update(bytes.fromhex(sha(record)))
        assert obs['timestamp_micros']==times[i]==timeline[i]['timestamp_micros'] and timeline[i]['raw']==i
        assert abs(timeline[i]['model_time']+.0-(i*.02-1.98))<1e-7
        E=np.array(frame['T_world_from_ego'])
        tracks={v['track_id']:v for v in frame['objects']}
        boxes={v['track']:v for v in obs['boxes']}
        for j,a in enumerate(act):
            tid=roster[str(a)]
            assert (tid in boxes)==(tid in tracks)==bool(av[i,j])
            if not av[i,j]:continue
            b=boxes[tid];t=tracks[tid]
            assert t['type']==1
            p=E[:3,:3]@t['center_vehicle']+E[:3,3]
            r=E[:3,:3]@Rotation.from_euler('z',t['heading_vehicle']).as_matrix()
            xyz[i,j]=p
            m=np.array(b['world_from_actor']).reshape(4,4)
            annot_err=max(annot_err,np.max(abs(m[:3,3]-p-[0.,0.,dz[i]])))
            rot_err=max(rot_err,np.max(abs(m[:3,:3]-r)))
            m=T@m
            np.testing.assert_allclose(m[:3,3],bank['base_positions'][i,j],atol=3e-6,rtol=0)
            Q=Rotation.from_matrix(m[:3,:3]/scale).as_quat()
            stored=bank['base_quaternions'][i,j,[1,2,3,0]].astype(float)
            assert min(norm(Q-stored),norm(Q+stored))<1e-6
            assert bank['reliable_body'][i,j]==(b.get('measured_lidar_points',0)>=5)
            aligned+=1
    assert annot_err<1e-6 and rot_err<1e-6
    # Poses on absent raws are nearest-filled. They are excluded from trajectory statistics.
    for j in range(len(act)):
        valid=np.flatnonzero(av[:,j])
        for i in np.flatnonzero(~av[:,j]):xyz[i,j]=xyz[valid[np.argmin(abs(valid-i))],j]
    # Physical cameras use the fixed 20 ms model grid. Compare both the learned
    # correction and the base render interpolation against actual capture times.
    EX=np.zeros((199,3,16,3));ACTUAL=np.zeros_like(EX);EXBASE=np.zeros_like(EX)
    ALIVE=np.zeros((199,3,16),bool);support=np.zeros((199,3,16),int)
    train=support.copy();px=np.full_like(support,np.nan,dtype=float)
    off_ms=np.zeros((199,3));raws=np.arange(199)
    for i in raws:
        for k,cam in enumerate(CAMS):
            v=views[i,cam];u=rawcams[i,cam]
            shift=np.zeros((4,4));shift[2,3]=dz[i]
            np.testing.assert_allclose(np.array(v['T_source_world_from_camera']),np.array(u['T_world_from_camera'])+shift,atol=1e-8,rtol=0)
            assert v['timestamp_s']==u['timestamp_s'] and v['K']==u['K']
            f=max(0.,min(198.,(v['model_timestamp']+1.98)/.02))
            lo=math.floor(f);hi=min(198,lo+1);w=f-lo
            assert lo==i
            EX[i,k]=unpack((1-w)*res[lo]+w*res[hi])[0]
            ALIVE[i,k]=av[round(f)]
            EXBASE[i,k]=xyz[lo]*(1-w)+xyz[hi]*w
            ms=off_ms[i,k]=(v['timestamp_s']*1e6-times[i])/1000
            weight=0 if hi==i else ms*1000/(times[hi]-times[i])
            assert 0<=weight<=1
            ACTUAL[i,k]=(1-weight)*xyz[lo]+weight*xyz[hi]
            lens=np.array(u['T_world_from_camera']);K=np.array(v['K'])
            def project(p):
                cam_xyz=(p-lens[:3,3])@lens[:3,:3]
                uv=cam_xyz@K.T
                return 2*uv[:,:2]/np.maximum(uv[:,2:],1e-9),cam_xyz[:,2]
            before,depth=project(EXBASE[i,k]);after,_=project(EXBASE[i,k]+EX[i,k])
            co=coverage[f'{i:03}_{k}.npz']
            support[i,k]=co['physical']['positive'];train[i,k]=co['train']['positive']
            sel=(support[i,k]>0)&av[i]&ALIVE[i,k]&(depth>.5)
            px[i,k,sel]=norm(after-before)[sel]
    results={};series={}
    for j,a in enumerate(act):
        tag=f'a{a-1}'
        valid=av[:,j]
        ids=np.flatnonzero(valid)
        pairs=valid[1:]&valid[:-1]
        triple=pairs[1:]&pairs[:-1]
        r=xyz[:,j];delta=dw[:,j]
        step=100*norm(np.diff(delta,axis=0))
        jump=100*norm(np.diff(delta,n=2,axis=0))
        def peak(v,idx):
            ix=np.flatnonzero(idx)
            if not len(ix):return None
            t=int(ix[np.argmax(v[ix])])
            return [t+1,fl(v[t])]
        def jerk(p):return summary(100*norm(np.diff(p,n=2,axis=0))[triple])
        def speed(p):return summary((norm(np.diff(p,axis=0))*1e6/np.diff(times))[pairs])
        rapid=relative_angle(q[:-1,j],q[1:,j])
        visible=valid&(support[:,:,j].sum(1)>0)
        absz=abs(z[valid,j])
        output=dict(raws=len(ids),range=[int(ids.min()),int(ids.max())],reliable=int(bank['reliable_body'][:,j].sum()),
           physical_positive_raws=int(visible.sum()),translation_cm=summary(norm(delta[valid])*100),
           visible_translation_cm=summary(norm(delta[visible])*100),rotation_deg=summary(ang[valid,j]),
           max_translation_limit_fraction=fl(absz[:,:3].max()),max_rotation_limit_fraction=fl(absz[:,3:].max()),
           saturated_components=int((absz>=.95).sum()),step_correction_cm=summary(step[pairs]),
           peak_step_end_raw_cm=peak(step,pairs),step_rotation_deg=summary(rapid[pairs]),
           peak_second_difference_center_raw_cm=peak(jump,triple),
           correction_second_difference_cm=summary(jump[triple]),original_second_difference_cm=jerk(r),
           learned_second_difference_cm=jerk(r+delta),raw_speed_mps=speed(r),learned_speed_mps=speed(r+delta))
        phys=ALIVE[:,:,j]
        supervised=train[:,:,j]>0
        train_av=phys.copy();train_av[:,0]=valid
        masks=support[:,:,j]>0
        output['positive_but_not_rendered']={key:[[int(i),int(k),int(zp[i,k,j])] for i,k in np.argwhere(mask&~appear)]
            for key,zp,mask,appear in [('train',train,supervised,train_av),('physical',support,masks,phys)]}
        output['physical']={}
        for k,cam in enumerate(CAMS):
            selected=masks[:,k]&phys[:,k]&valid
            u=EX[:,k,j]
            gap=EXBASE[:,k,j]-ACTUAL[:,k,j]
            output['physical'][cam]=dict(views=int(selected.sum()),pixels=int(support[:,k,j].sum()),
              residual_cm=summary(100*norm(u)[selected]),residual_center_px=summary(px[:,k,j][np.isfinite(px[:,k,j])]),
              model_clock_base_error_cm=summary(100*norm(gap)[selected]),
              corrected_vs_timed_annotation_cm=summary(100*norm(gap+u)[selected]))
        diff=(EXBASE[:,0,j]+EX[:,0,j])-(r+delta)
        both=valid&phys[:,0]&supervised[:,0]&masks[:,0]
        output['native_to_physical_front_cm']=dict(n=int(both.sum()),
             base_motion=summary(100*norm(EXBASE[:,0,j]-r)[both]),
             residual_change=summary(100*norm(EX[:,0,j]-delta)[both]),
             effective_pose_difference=summary(100*norm(diff)[both]))
        output['pairs']={}
        for l,h in [(0,1),(0,2),(1,2)]:
            double=valid&masks[:,l]&masks[:,h]&phys[:,l]&phys[:,h]
            if not double.any():continue
            pair=CAMS[l]+'_'+CAMS[h]
            output['pairs'][pair]=dict(same_raw_exposure_gap_ms=summary(abs(off_ms[:,l]-off_ms[:,h])[double]),
                physical_residual_difference_cm=summary(100*norm(EX[:,l,j]-EX[:,h,j])[double]),
                training_residual_difference_cm=summary(100*norm((delta if not l else EX[:,l,j])-EX[:,h,j])[double&supervised[:,l]&supervised[:,h]]))
        results[tag]=output
        if tag in ('a3','a11'):
            series[tag]=[[int(i),*[fl(v) for v in delta[i]*100],fl(ang[i,j]),
                         fl(step[i-1]) if i>0 and pairs[i-1] else None,*map(int,support[i,:,j])] for i in ids]
    return dict(schema='hyporender.trajectory.v1',checkpoint=ck,step=10000,
        inputs={'sources':{str(f.name):sha(f) for f in [Path(__file__),R/'config_C.json',R/'base_code/editable_models.py',R/'code/checkpoint.py',
         R/'code/train.py',R/'views.json',R/'inputs/transform_matrix.txt',R/'inputs/s1_dz.json',FRAME,FRAME.parent/'views.json',N/'masks/coverage.json']},
         'observation_digest':obs_hash.hexdigest()},alignment=dict(track_frames=aligned,translation_max_error_m=annot_err,
             matrix_max_abs=rot_err),pose_optimizer_steps=int(bank['n_updates']),freeze_until=cfg['editable_freeze_pose_until'],
        model_component_limits=dict(translation_cm=bound*100,rotation_deg_approx=angle,saturation_fraction=.95),
        max_tanh_fraction_all=fl(np.abs(z).max()),saturated_components_all=int((np.abs(z)>=.95).sum()),
        exposure_ms={c:summary(off_ms[:,k]) for k,c in enumerate(CAMS)},actors=results,detail=series,
        detail_order=['raw','dx_world_cm','dy_world_cm','dz_world_cm','local_angle_deg','adjacent_correction_change_cm',
                      'positive_front_px480','positive_left_px480','positive_right_px480'],
        method=['The I10 correction is a per-time per-actor 6D tensor; model axes translated, local rotation postmultiplied. Interpolate logits before tanh. Bounds apply per component.',
            'Base poses validated against raw Waymo world poses plus the one frame-wise z offset. Raw trajectory statistics are reported without that offset. Consecutive valid annotation frames only.',
            'Second differences are positional changes per two frames, not acceleration. Camera pairs require the same labeled and available actor, not the same measured return. Physical projections track the center at 960x640.',
            'Training front samples raw time. Physical and side samples interpolate at model_timestamp. The physical reference uses measured camera time and true scan intervals. No extrapolation past the final frame.',
            'Neither label support nor the magnitude of a learned correction measures annotation accuracy or verifies independent motion truth.'])
if __name__=='__main__':
    assert sys.argv[1:] in (['--write'],['--verify'])
    print('budget',budget(),flush=True)
    doc=analyse()
    b=(json.dumps(doc,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n').encode()
    dest=HERE/'trajectory.json'
    assert len(b)<500000
    if sys.argv[1]=='--write' and not dest.exists():
        with dest.open('xb') as f:f.write(b)
    assert dest.read_bytes()==b
    print('OK',dest,sha(dest),len(b),budget())

