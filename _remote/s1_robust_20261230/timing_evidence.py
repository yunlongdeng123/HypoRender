"""Audit trajectory clocks with Waymo camera-synced boxes. No training, GPU, exports or torch.load.
CUDA_VISIBLE_DEVICES='' taskset -c 3 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB timing_evidence.py --write
Use --verify to replay the input hashes, model and independent comparisons.
"""
import sys,os,hashlib,math,json
from pathlib import Path
from collections import Counter,defaultdict
if not __debug__:raise RuntimeError('Assertions must be enabled')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'s1_unified_20261223')]
from trajectory import W,N,R,CAMS,FRAME,read,sha,np,fl,norm,get_bank,budget
import clock_check as clock
import cv2
sys.path.insert(0,str(R/'engine/scene'))
from waymo_calibration import read_named_camera_calibration
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
TARGET=HERE/'timing_evidence.json'
OPT=np.array([[0.,-1.,0.,0.],[0.,0.,-1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]])
METHODS=['raw','current_base','current_learned','scan_pose','scan_column','scan_solved']
CAM=['FRONT','FRONT_LEFT','FRONT_RIGHT']
RGB=[0,35,47,59,62,67,73,79,97,109,154,198]
class Unsupported(ValueError):pass
def project(T,K,p):
    q=T[:3,:3].T@(p-T[:3,3])
    if q[2]<=0:raise Unsupported('behind_camera')
    return (K@q)[:2]/q[2]
def compose(sensor,t):
    m=np.eye(4)
    m[:3,:3],m[:3,3]=sensor.ego(t)
    return m@np.linalg.inv(OPT@sensor.ego_to_camera)
def sample_offset(center):
    return .1*(.5-math.atan2(center[1],center[0])/(2.*math.pi))
def segment(i,t,lookup):
    """Bracketing endpoints for t in seconds relative to frame i start.
    lookup[raw] = (int frame start us, sweep offset s, world center m).
    Return a signed neighboring index and a nonnegative interpolation weight.
    """
    ti,ts,_=lookup[i]
    if abs(t-ts)<=1e-12:return i,0.
    j=i+(1 if t>ts else -1)
    if j not in lookup:raise Unsupported('no_consecutive_scan')
    tj,sj,_=lookup[j]
    dt=(tj-ti)*1e-6
    if abs(abs(dt)-.1)>.005:raise Unsupported('scan_gap')
    delta=dt+sj-ts
    if (j-i)*delta<=0:raise Unsupported('nonmonotone_scan')
    weight=(t-ts)/delta
    if not 0<=weight<=1:raise Unsupported('outside_bracket')
    return j,weight
def interpolate(i,t,lookup):
    j,w=segment(i,t,lookup)
    return lookup[i][2]*(1.-w)+lookup[j][2]*w
def solve(i,track,s):
    """No synced labels or target columns. Solve predicted readout time from the native distorted projection."""
    t=s.t
    for _ in range(12):
        x=interpolate(i,t,track)
        r,o=s.ego(t)
        new,z,uv=s.observed(r.T@(x-o))
        if not np.isfinite(new) or z<=0:raise Unsupported('invalid_projection')
        if not 0<=uv[0]+.5<s.c.width:raise Unsupported('outside_readout')
        if abs(t-new)<1.e-8:return new
        t=new
    raise Unsupported('no_convergence')
def tests():
    x={0:(0,.05,np.array([1.,0,0])),1:(100000,.05,np.array([2.,0,0])),3:(300000,.05,np.array([3.,0,0]))}
    np.testing.assert_allclose(interpolate(1,.03,x),[1.8,0,0])
    np.testing.assert_allclose(interpolate(0,.07,x),[1.2,0,0])
    assert segment(1,.05,x)==(1,0.)
    for i,t in [(0,0),(1,.06),(3,.03),(0,.2)]:
        try:segment(i,t,x)
        except Unsupported:continue
        raise AssertionError('unbracketed interpolation')
def rgb(i,im,native,dist,K2):
    original=cv2.imdecode(np.frombuffer(im.image,'B'),cv2.IMREAD_COLOR)
    png=cv2.imread(str(R/f'inputs/image/image_0/0065{i:03}.png'))
    assert np.array_equal(original,png) and original.shape==(1280,1920,3)
    xy=cv2.initUndistortRectifyMap(native,dist,None,K2,(960,640),cv2.CV_32FC1)
    high=cv2.remap(original,*xy,cv2.INTER_LINEAR)[:,:,::-1]
    rgb=W/'s1_d_hires_20261227/rgb'
    actual=rgb/('holdout' if i%5==4 else 'train')/f'physical/{i:03}_CAM_FRONT.u8'
    assert high.tobytes()==actual.read_bytes()
    legacy=(W/'s1_vehicle_full_20261230/rgb' if i%5==4 else rgb/'train')/f'legacy_front/{i:03}.u16'
    assert original[:,:,::-1].astype('i4').reshape(640,2,960,2,3).sum((1,3)).astype('<u2').tobytes()==legacy.read_bytes()
def distribution(v):
    if not len(v):return None
    x=np.asarray(v)
    assert np.isfinite(x).all()
    return dict(mean=fl(x.mean()),p50=fl(np.median(x)),p95=fl(np.percentile(x,95)))
def subset(all_rows,cam=None,speed=None):
    rows=[q for q in all_rows if (cam is None or q['camera']==cam) and (speed is None or q['speed_group']==speed)]
    valid=[q for q in rows if q['reason']=='paired']
    d=dict(available=len(rows),n=len(valid),actors=len(set(q['actor'] for q in valid)),
           exclude=dict(Counter(q['reason'] for q in rows if q['reason']!='paired')))
    if not valid:return d
    d['world_cm']={key:distribution([q['world_cm'][key] for q in valid]) for key in METHODS}
    d['pixel_960']={key:distribution([q['pixel_960'][key] for q in valid]) for key in METHODS}
    d['clock_ms']={key:distribution([q['clock_ms'][key] for q in valid]) for key in ['scan','pose','column','solver_abs_error']}
    d['scan_solved_better_world']=sum(q['world_cm']['scan_solved']<q['world_cm']['current_base'] for q in valid)
    d['scan_solved_better_px']=sum(q['pixel_960']['scan_solved']<q['pixel_960']['current_base'] for q in valid)
    if cam=='FRONT':d['native_train_pixel_960']=distribution([q['native_train_px'] for q in valid])
    return d
def group(rows):
    return {name:{'all':subset(rows,speed=s),**{cam:subset(rows,cam,s) for cam in CAM}}
            for name,s in [('all',None),('slow','slow'),('fast','fast')]}
def audit():
    tests()
    assert sha(HERE/'trajectory.py')==read(HERE/'trajectory.json')['inputs']['sources']['trajectory.py']
    checkpoint,bank=get_bank()
    cfg=read(R/'config_C.json')
    roster=read(R/'evidence/actor_roster.json')
    common=read(HERE/'common.json')['mapping']['common']
    active={f'a{a-1}':j for j,a in enumerate(cfg['dynamic_actor_ids'])}
    assert set(common)==set(active)-{'a13','a18'} and len(common)==14
    aliases={roster[str(int(tag[1:])+1)]:tag for tag in common}
    T=np.loadtxt(R/'inputs/transform_matrix.txt')
    scale=norm(T[:3,0]);basis=T[:3,:3]/scale
    np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1.e-8)
    dz=np.array(read(R/'inputs/s1_dz.json')['dz_m'])
    tracks=defaultdict(dict);frame_data=read(FRAME)
    for i,f in enumerate(frame_data):
        E=np.array(f['T_world_from_ego'])
        for o in f['objects']:
            tag=aliases.get(o['track_id'])
            if not tag:continue
            xyz=clock.world(E,np.array(o['center_vehicle']))
            tracks[tag][i]=(int(f['timestamp_us']),sample_offset(o['center_vehicle']),xyz)
            model=clock.world(T,xyz+[0.,0.,dz[i]])
            np.testing.assert_allclose(model,bank['base_positions'][i,active[tag]],atol=3.e-6,rtol=0)
    for tag in common:
        assert sorted(tracks[tag])==np.flatnonzero(bank['available'][:,active[tag]]).tolist()
    logits=bank['residual'][:,:,:3].astype(float)
    def learned(a,i,j,w):
        b=active[a]
        return np.tanh((1.-w)*logits[i,b]+w*logits[j,b])@basis*cfg['editable_pose_translation_bound_m']
    V={(v['raw'],v['camera']):v for v in read(R/'views.json')}
    assert len(V)==597 and sha(R/'views.json')==read(N/'F10/manifest.json')['views_sha']
    result=[];front_distance=[];errK=[];errE=[];count=Counter()
    for i,f in clock.records(*clock.SOURCES['065']):
        images={im.name:im for im in f.images};sensors={}
        ego=clock.pose(f.pose);t0=f.timestamp_micros*1.e-6
        native=np.loadtxt(R/f'inputs/pose/0065{i:03}.txt')
        native[2,3]-=dz[i]
        np.testing.assert_allclose(native,ego,atol=1.e-7,rtol=0)
        kn,cn=read_named_camera_calibration(R/f'inputs/calib/0065{i:03}.txt',[0])
        native=native@np.linalg.inv(cn[0])
        for cal in f.context.camera_calibrations:
            if cal.name>3:continue
            k=cal.name-1;im=images[cal.name];v=V[i,CAMS[k]]
            sensor=clock.Sensor(cal,im,t0)
            assert sensor.rtl and v['timestamp_s']==im.pose_timestamp and v['frame_timestamp_us']==f.timestamp_micros
            K2=np.diag([2.,2.,1.])@np.array(v['K'])
            np.testing.assert_allclose(K2,np.diag([.5,.5,1.])@sensor.K,atol=1.e-8,rtol=0)
            P=np.array(v['T_source_world_from_camera']);P[2,3]-=dz[i]
            np.testing.assert_allclose(P,compose(sensor,sensor.t),atol=1.e-8,rtol=0)
            if k==0:
                front_distance.append(100*norm(P[:3,3]-native[:3,3]))
                errK.append(np.max(abs(kn[0]-sensor.K)))
                errE.append(np.max(abs(cn[0]-OPT@sensor.ego_to_camera)))
                if i in RGB:rgb(i,im,sensor.K,sensor.dist,K2)
            sensors[CAM[k]]=sensor,P,v,K2
        for o in f.laser_labels:
            a=aliases.get(o.id)
            if a is None:continue
            count['tracked']+=1
            track=tracks[a];stamp,tau,p=track[i]
            assert o.type==1 and f.timestamp_micros==stamp
            np.testing.assert_allclose(p,clock.world(ego,clock.center(o.box)),rtol=0,atol=1.e-7)
            assert abs(clock.scan(clock.center(o.box))-tau)<1.e-12
            if not (o.metadata.HasField('speed_x') and o.metadata.HasField('speed_y')):
                count['missing_speed']+=1;continue
            name=o.most_visible_camera_name
            if name not in sensors:count['camera_out_of_scope']+=1;continue
            if not o.HasField('camera_synced_box') or o.camera_synced_box.length<=0:
                count['missing_sync']+=1;continue
            s,P,v,K2=sensors[name]
            sync=clock.center(o.camera_synced_box)
            t,z,uv=s.observed(sync)
            if not (z>0 and 0<=uv[0]+.5<s.c.width and 0<=uv[1]+.5<s.c.height):
                count['synced_center_out_of_frame']+=1;continue
            speed=math.hypot(o.metadata.speed_x,o.metadata.speed_y)
            row=dict(actor=a,raw=i,camera=name,speed_mps=fl(speed),speed_group='fast' if speed>=4 else 'slow')
            result.append(row)
            # Reference center is in the sensor's *column-time* ego frame.
            egoR,egoP=s.ego(t)
            reference=egoR@sync+egoP
            target=project(compose(s,t),K2,reference)
            inv=cv2.undistortPoints(uv.reshape(1,1,2),s.K,s.dist,P=K2)[0,0]
            assert norm(inv-target)<.02
            frac=(v['model_timestamp']+1.98)/.02-i
            assert 0<frac<1
            try:
                # At the final frame I10 would clamp to raw 198. A fair, unextrapolated
                # paired comparison requires adjacent labels for every interpolated method.
                if i+1 not in track:raise Unsupported('no_next_current')
                if abs(track[i+1][0]-stamp-100000)>5000:raise Unsupported('gap_current')
                base=p*(1-frac)+track[i+1][2]*frac
                current=base+learned(a,i,i+1,frac)
                pose=interpolate(i,s.t,track)
                column=interpolate(i,t,track)
                solved_t=solve(i,track,s)
                solved=interpolate(i,solved_t,track)
                estimates=[p,base,current,pose,column,solved]
                cams=[P,P,P,P,compose(s,t),compose(s,solved_t)]
                pix=[norm(project(C,K2,x)-target) for C,x in zip(cams,estimates)]
                if name=='FRONT':
                    row['native_train_px']=fl(norm(project(native,K2,p+learned(a,i,i,0.))-uv/2))
                row.update(reason='paired',world_cm={k:fl(100*norm(x-reference)) for k,x in zip(METHODS,estimates)},
                    pixel_960={k:fl(dx) for k,dx in zip(METHODS,pix)},
                    clock_ms={k:fl(dt*1000) for k,dt in zip(['scan','pose','column','solved','solver_abs_error'],
                              [tau,s.t,t,solved_t,abs(solved_t-t)])},current_fraction=fl(frac),
                    pose_segment=[fl(x) for x in segment(i,s.t,track)],solved_segment=[fl(x) for x in segment(i,solved_t,track)])
            except Unsupported as exc:row['reason']=str(exc)
    assert max(errK)<1.e-7 and max(errE)<1.e-7
    assert count['tracked']==sum(len(v) for v in tracks.values())
    assert count['tracked']==len(result)+sum(v for k,v in count.items() if k!='tracked')
    by_actor={}
    for a in common:
        rr=[r for r in result if r['actor']==a]
        by_actor[a]=group(rr)
    canonical=json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    example_raws={'a3':[0,15,35,62,79,97,198],'a11':[35,47,59,62,73,109],'a12':[59,67,97],'a20':[128,154]}
    cases=[r for r in result if r['raw'] in example_raws.get(r['actor'],[])]
    return dict(schema='hyporender.timing-evidence.v1',status='REPLAYED',scene='065',common=common,counts=count,
        paired=group(result),actors=by_actor,examples=cases,
        coordinate_checks=dict(cameras=597,front_poses=199,max_intrinsic_delta=fl(max(errK)),max_extrinsic_delta=fl(max(errE)),
          front_pose_separation_cm=distribution(front_distance),rgb_raws=RGB,rgb='JPEG == native PNG, native u16 box sums, physical Brown u8 verified'),
        sources=dict(code=sha(Path(__file__)),trackbank=sha(HERE/'trajectory.py'),clock=sha(Path(clock.__file__)),
            mapping=sha(HERE/'common.json'),checkpoint=checkpoint,tfrecord=clock.SOURCES['065'][-1],
            frames=sha(FRAME),views=sha(R/'views.json'),rows=hashlib.sha256(canonical).hexdigest()),
        definitions=[
          'One most_visible_camera_name per Waymo laser label. Three cameras. Sync comparison requires metadata speed_x/y. Fast >= 4 m/s ground-plane world speed. All means pooled by observation.',
          'available counts all synced references in the camera footprint. n uses one common support for all methods. No extrapolation or gap bridging. Unsupported and solver failures are counted separately.',
          'raw = original box held fixed; current_base = actual model_timestamp linear interpolation; current_learned = current_base plus frozen I10 bounded translation. These use the central exposure pose for 960 projection.',
          'scan_pose = interpolate scan-anchored neighbors at pose_timestamp. scan_column = target-time diagnostic, uses synchronized center column. scan_solved = forward fixed-point iteration independent of camera_synced_box after selection. Neither scan method applies learned corrections.',
          'World cm = 3D Euclidean error versus camera_synced_box transformed at observed column readout time. Pixel 960 = Euclidean projection-center discrepancy against rectified center in physical K. Native front is separate: raw time, unrectified RGB, pinhole K against Brown target. No raster rounding.',
          'The synchronized labels test sensor-clock consistency. They are not independent hand-tracked motion truth. No rendered quality or training claim.'])
if __name__=='__main__':
    assert sys.argv[1:] in (['--write'],['--verify'])
    print(budget(),flush=True)
    doc=audit()
    data=(json.dumps(doc,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()
    assert len(data)<500000
    if sys.argv[1]=='--write' and not TARGET.exists():
        with TARGET.open('xb') as f:f.write(data)
    assert TARGET.read_bytes()==data
    print('PASS',sha(TARGET),len(data),budget(),doc['counts'])
    for name in ('all','fast','slow'):
        x=doc['paired'][name]['all']
        print(name,x['available'],x['n'],x['exclude'],[d['mean'] for d in x['world_cm'].values()],[d['mean'] for d in x['pixel_960'].values()])

