"""a18 physical training-view identity check (not a holdout or checkpoint selection score).
With drivingeditor python use 'tail_actor.py --check' without CUDA, or
'EXPECTED_BOOT=<boot> ... tail_actor.py L10 <attempt>' for a frozen restore.
Inside screen10.run invoke audit(b,tag,out) within its existing phase guard.
"""
import os,sys,time,json,argparse,itertools,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
if __name__=='__main__' and '--check' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']=''
from screen import B,J,z,c,torch,sha,save,read
import cv2,numpy as np
import native_rgb as physical
cv2.setNumThreads(1)
ACTOR=19
TRACK='ZhAu9aP292jvEwe8VV0kAg'
ALIAS=B.parent/'scene065_edit_20261213/candidates.json'
L=z.W/'s1_vehicle_lr_20261228'
TAGS={'L10':L,'P10':J,'P05':J}
FRAMES=(197,198)
VIEWS=[(i,k) for i in FRAMES for k in z.CAM]
PINS={ALIAS:'e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80',
      z.R/'code/rendering.py':'ef666039431cf1a238acad2e4d85e92e5efb21e754386c668df70947a3728468',
      z.R/'base_code/pair_render.py':'252ece576d1b3d8574ccdb780685fb904c801791d5827d512602e1669c8978cc',
      Path(c.__file__):'8e2025823e2b6b05773c505004296cb21f9bb8585804f76c9d5ecb3e8a28ff04'}
assert __debug__ and all(sha(p)==h for p,h in PINS.items())
def milestone(tag):
    base=TAGS[tag]
    step=int(tag[1:])*1000
    path=base/'scale_z/10000/run/complete_010000.pt' if step==10000 else base/'P05/job/formal_SH/complete_005000.pt'
    cert=read(path.with_suffix('.pt.json'))
    manifest=base/'score'/tag/'manifest.json'
    m=read(manifest)
    assert m['step']==cert['step']==step and (m['formal'] if step==10000 else m['source']==sha(B/'score/bridge.py')) and m['status']=='PASS' and m['optimizer_updates']==0
    if step==10000:assert m['views_sha']==sha(z.VIEWS) and m['plan']==sha(z.BUILD)
    else:assert m['plan']==sha(z.BUILD) and m['views']==117
    assert m['runtime']==str(z.R)
    assert m['held']==z.HELD and not set(m['held']).intersection(FRAMES)
    assert m['checkpoint']==cert['sha256'] and Path(m['checkpoint_path'])==path
    assert path.stat().st_size==cert['bytes']
    if tag=='L10':
        assert m['checkpoint']=='7e80f5a3cd871f4cf956935dd12a9ff15823a92913a45d2d53798558f70bbd98'
    return path,m['checkpoint'],sha(manifest)
def annotations():
    cfg=read(z.R/'config_C.json')
    roster=Path(cfg['editable_root'])/'actor_roster.json'
    assert read(ALIAS)['aliases']['a18']==read(roster)[str(ACTOR)]==TRACK
    assert ACTOR in cfg['dynamic_actor_ids']
    root=Path(cfg['editable_observations'])/'observations'
    seq={}
    for i in range(199):
        p=root/f'{i:03}.json'
        boxes=[v for v in read(p)['boxes'] if v['track']==TRACK]
        if boxes:
            assert len(boxes)==1
            seq[i]=(boxes[0],sha(p))
    assert tuple(seq)==FRAMES
    views={(x['raw'],x['camera']):x for x in read(z.VIEWS)}
    assert len(views)==597
    for k in VIEWS:
        assert views[k]['train'] and k[0] not in z.HELD
    return views,seq,sha(roster)
def inputs(row,box):
    i,camera=row['raw'],row['camera']
    # n.gt_for is deliberately restricted to held raw IDs. Here both times are
    # training observations and all three views must use physical camera rays.
    gt=physical.get_physical_rgb(i,camera).permute(1,2,0).numpy()
    valid=physical.get_physical_valid(camera).numpy()
    assert gt.shape==(640,960,3) and valid.shape==gt.shape[:2] and gt.dtype==np.float32
    for key in ('image','semantic','instance','valid'):
        assert sha(row[key])==row['input_sha256'][key]
    assert np.array_equal(c.n.to8(gt)[::2,::2],cv2.imread(row['image'],1)[:,:,::-1])
    assert np.array_equal(valid[::2,::2],cv2.imread(row['valid'],0)>0)
    inst=cv2.imread(row['instance'],-1)
    sem=np.load(row['semantic'],allow_pickle=False)
    match=(inst==ACTOR)&(sem>=13)&(sem<=18)&valid[::2,::2]
    assert int(match.sum())==({197:54,198:68}[i] if camera=='CAM_FRONT' else 0)
    body=match.repeat(2,0).repeat(2,1)&valid
    # Independent full 3D box, including any hidden portion. Avoid attributing
    # other actors inside this rectangle to the target.
    corners=np.array(list(itertools.product((-.5,.5),repeat=3)))*box['dimensions']
    transform=np.linalg.inv(row['T_source_world_from_camera'])@np.reshape(box['world_from_actor'],(4,4))
    camera_box=(transform@np.c_[corners,np.ones(8)].T)[:3]
    assert min(camera_box[2])>0
    h=np.diag([2.,2.,1.])@row['K']@camera_box
    xy=h[:2]/h[2]
    x0,y0=np.floor(xy.min(1)).astype(int)
    x1,y1=np.ceil(xy.max(1)).astype(int)
    roi=np.zeros_like(valid)
    if x1>0 and x0<960 and y1>0 and y0<640:roi[max(0,y0):y1,max(0,x0):x1]=True
    assert bool(roi.any())==(camera=='CAM_FRONT')
    meta=dict(raw=i,camera=camera,train=True,proxy_xyxy_960=[int(t) for t in (x0,y0,x1,y1)],
              actor_mask_480=int(match.sum()),projected_label_pixels_480=int((inst==ACTOR).sum()),
              lidar_points_in_box=box['measured_lidar_points'],box_near_far_m=[float(camera_box[2].min()),float(camera_box[2].max())],
              valid_pixels=int(valid.sum()),proxy_in_projected_box=int((roi&body).sum()),
              time=float(row['model_timestamp']),gt_sha256=hashlib.sha256(c.n.to8(gt).tobytes()).hexdigest())
    return gt,dict(full=np.ones_like(valid),valid=valid,projected_box=roi&valid,actor_proxy=body),meta
def opacity(a):
    return dict(max=float(a.max()),sum=float(a.sum(dtype='d')),nonzero=int((a>0).sum()),
                ge01=int((a>=.01).sum()),ge05=int((a>=.05).sum()),ge50=int((a>=.5).sum()))
def difference(x,y):
    # Float renderer values (including any out-of-gamut components), reduced
    # in float64. Quantized values only supplement the continuous comparison.
    d=abs(x.astype('d')-y)
    u=abs(c.n.to8(x).astype('i')-c.n.to8(y).astype('i'))
    return dict(mae=float(d.mean()),max=float(d.max()),sum=float(d.sum()),
                rgb255_mae=float(d.mean()*255),rgb255_max=float(d.max()*255),
                nonzero_pixels=int((d.max(1)>0).sum()),ge_one_level=int((d.max(1)>=1./255).sum()),
                changed_u8=int((u.max(1)>0).sum()),max_u8=int(u.max()))
def measure(gt,full,body_off,removed,solo,visible,static,other,masks):
    out={}
    for name,m in masks.items():
        if not m.any():
            out[name]=dict(pixels=0)
            continue
        x,y,w=full[m],body_off[m],removed[m]
        out[name]=dict(pixels=int(m.sum()),isolated=opacity(solo[m]),visible=opacity(visible[m]),
            static=opacity(static[m]),other_actors=opacity(other[m]),
            full_vs_removed=difference(x,w),body_only=difference(x,y),shadow_after_body=difference(y,w),
            full_vs_real=difference(x,gt[m]),removed_vs_real=difference(w,gt[m]))
    return out
def crop(out,meta,gt,full,removed,solo,visible):
    assert meta['camera']=='CAM_FRONT'
    x0,y0,x1,y1=meta['proxy_xyxy_960']
    x=(x0+x1)//2;y=(y0+y1)//2
    sl=np.s_[y-48:y+48,x-64:x+64]
    def mono(t):return np.repeat(t[sl][:,:,None],3,2)
    parts=[gt[sl],full[sl],removed[sl],mono(solo),mono(visible),abs(full[sl]-removed[sl])*8]
    u8=c.n.to8(np.concatenate(parts,1))[:,:,::-1]
    path=out/f'a18_{meta["raw"]:03}_CAM_FRONT.png'
    assert not path.exists() and cv2.imwrite(str(path),u8)
    assert np.array_equal(cv2.imread(str(path),1),u8)
    return dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,xyxy_960=[x-64,y-48,x+64,y+48])
def frame(b,cam,ids,owner_slot,available):
    from gaussian_renderer import merge_kwargs
    def arr(v):
        assert torch.isfinite(v).all()
        return v.detach().cpu().numpy()
    pkg=b.render(cam,aux=False)
    full=arr(pkg['render'].permute(1,2,0))
    owners=pkg['feature']
    visible=arr(owners[5+owner_slot]);static=arr(owners[4])
    other=arr(owners[5:].sum(0)-owners[5+owner_slot])
    env=pkg['env_rgb']
    del pkg,owners
    assert full.shape==(640,960,3)
    if bool(ids.any()) and available:
        solo=arr(b.independent(cam,ACTOR)['alpha'][0])
        # Intervene on dynamic mask alone, leaving the shadow caster enabled.
        s,state=b.states(cam)
        assert state['mask'].shape==ids.shape
        state=dict(state,mask=state['mask']&~ids)
        rgb,feat,_,a,*scratch=b._pass(cam,merge_kwargs(s,state))
        assert not feat[5+owner_slot].count_nonzero()
        body_off=arr((rgb+(1-a)*env).permute(1,2,0))
        del s,state,rgb,feat,a,scratch
        source='isolated render'
    else:
        # With no assigned or active Gaussians the body contribution is
        # identically zero. Still render the real deletion to catch shadows.
        assert not visible.any()
        solo=np.zeros_like(visible)
        body_off=full
        source='empty actor set' if not bool(ids.any()) else 'inactive pose'
    del env
    drop=b.render(cam,delete=ACTOR,aux=False)
    assert not drop['feature'][5+owner_slot].count_nonzero()
    removed=arr(drop['render'].permute(1,2,0))
    return full,body_off,removed,solo,visible,static,other,source
def controls(b):
    return [b.dynamic._xyz,b.dynamic._opacity,b.dynamic._scaling,b.dynamic._actor_id,
            b.static._xyz,b.static._opacity,b.static._scaling,b.bank.residual,b.shadow.strength]
def valid_record(tag,digest,filename):
    data=read(filename)
    assert data['status']=='PASS' and data['checkpoint']==digest and data['tag']==tag
    assert data['source']==sha(__file__) and data['updates']==0 and data['training_only']
    assert [(v['raw'],v['camera']) for v in data['rows']]==VIEWS
    assert len(data['crops'])==2 and all(sha(x['path'])==x['sha256'] for x in data['crops'])
    return data
@torch.no_grad()
def audit(b,tag,out):
    """The caller owns the phase guard and has verified the restored checkpoint."""
    from common import ACTORS
    assert tag in TAGS and b.step==int(tag[1:])*1000 and b.handoff is None and b.shadow_enabled
    assert torch.cuda.is_available() and c.f.boot()==os.environ['EXPECTED_BOOT']
    out=Path(out)
    assert out.is_dir() and out.resolve().is_relative_to(J.resolve())
    path,digest,manifest=milestone(tag)
    dest=B/f'tail_actor_{tag}.json'
    if dest.exists():return valid_record(tag,digest,dest)
    started=time.monotonic()
    view,boxes,roster=annotations()
    slot=ACTORS.index(ACTOR)
    assert list(ACTORS)==list(b.args.dynamic_actor_ids) and b.bank.index[ACTOR]==slot
    assert torch.where(b.bank.available[:,slot])[0].tolist()==list(FRAMES)
    ids=b.dynamic._actor_id==ACTOR
    assert ids.ndim==1 and len(ids)==len(b.dynamic._xyz)
    n=int(ids.sum())
    params=controls(b)
    versions=[v._version for v in params]
    count_before=(len(b.static._xyz),len(b.dynamic._xyz))
    grid=torch.stack(torch.meshgrid(torch.arange(640,device='cuda',dtype=torch.float32),
                     torch.arange(960,device='cuda',dtype=torch.float32),indexing='ij')[::-1],dim=-1)
    rows=[];crops=[]
    for key in VIEWS:
        i,camera=key
        gt,masks,m=inputs(view[key],boxes[i][0])
        cam=c.n.hi_camera(b.scene.get_physical(i,camera),grid,view[key])
        assert not cam.legacy_front and abs(cam.timestamp-m['time'])<1.e-7
        pose_ok=bool(b.bank.pose_for(cam)[2][slot])
        full,body_off,deleted,solo,vis,stat,other,method=frame(b,cam,ids,slot,pose_ok)
        stats=measure(gt,full,body_off,deleted,solo,vis,stat,other,masks)
        rows.append(dict(m,pose_available=pose_ok,alpha_source=method,stats=stats))
        if camera=='CAM_FRONT':crops.append(crop(out,m,gt,full,deleted,solo,vis))
    torch.cuda.synchronize()
    assert b.step==int(tag[1:])*1000 and versions==[v._version for v in controls(b)]
    assert count_before==(len(b.static._xyz),len(b.dynamic._xyz))
    assert all(t.grad is None for t in params)
    op=b.dynamic._opacity[ids].sigmoid().reshape(-1)
    scale=b.dynamic.get_scaling[ids].amax(1)/b.scale if n else None
    result=dict(status='PASS',tag=tag,training_only=True,raw=list(FRAMES),views=len(rows),resolution=[960,640],
                actor='a18',label_id=ACTOR,track=TRACK,gaussians=n,actor_gaussians_present=bool(n),
                max_opacity=float(op.max()) if n else None,opacity_above_05=int((op>.05).sum()),
                median_largest_sigma_m=float(scale.median()) if n else None,shadow_strength=float(b.shadow.strength[slot]),
                totals=dict(full_u8_changed=sum(v['stats']['full']['full_vs_removed']['changed_u8'] for v in rows),
                    actor_u8_changed=sum(v['stats']['actor_proxy'].get('full_vs_removed',{}).get('changed_u8',0) for v in rows),
                    full_max_delta=max(v['stats']['full']['full_vs_removed']['max'] for v in rows),
                    visible_peak=max(v['stats']['full']['visible']['max'] for v in rows)),
                rows=rows,crops=crops,updates=0,step=b.step,checkpoint=digest,manifest=manifest,boot=c.f.boot(),
                source=sha(__file__),roster=roster,inputs={p.name:v for p,v in PINS.items()},
                observations={str(i):v[1] for i,v in boxes.items()},physical_views=sha(z.VIEWS),
                seconds=time.monotonic()-started,
                crop_order=['real','full','delete body and caster','isolated opacity','visible contribution','absolute RGB change x8'],
                protocol=[
                 'Training-only tail observations. Do not merge with held-out metrics. Physical camera, no fitted colors.',
                 'Actor proxy is the 480-grid instance label intersected with vehicle semantics and optical validity, repeated to native pixels. Projected box includes occlusions. Outside-FOV views have no proxy.',
                 'RGB differences use unclipped float rendering and float64 reductions. Quantized differences separately use round and saturate to 8 bit.',
                 'body_only removes Gaussian rows while retaining the caster. shadow_after_body compares that result with full removal including caster. Empty actor sets have exact zero body opacity, confirmed by the composite owner channel.',
                 'Presence of a track in the pose bank does not guarantee body representation. A null deletion effect does not establish perceptual correctness.'])
    save(dest,result)
    print('TAIL',tag,n,result['totals'],sha(dest),flush=True)
    return valid_record(tag,digest,dest)
def check():
    assert not torch.cuda.is_initialized()
    view,boxes,_=annotations()
    p,digest,_=milestone('L10')
    assert sha(p)==digest
    for key in VIEWS:
        gt,masks,meta=inputs(view[key],boxes[key[0]][0])
        print(key,meta['actor_mask_480'],int(masks['actor_proxy'].sum()),meta['proxy_xyxy_960'],meta['lidar_points_in_box'])
    x=np.zeros((3,4,3),dtype=np.float32)
    y=x.copy();y[0,0]=[1.e-4,0.,0.]
    mono=np.zeros(x.shape[:2],dtype=np.float32)
    stats=measure(x,x,x,y,mono,mono,mono,mono,{'full':mono==0,'empty':mono>0})
    s=stats['full']
    assert s['body_only']['nonzero_pixels']==0 and s['shadow_after_body']['nonzero_pixels']==1
    assert s['full_vs_removed']['changed_u8']==0 and stats['empty']['pixels']==0
    assert not torch.cuda.is_initialized()
    print('CPU PASS six physical training views, B0 checkpoint digest and empty-owner arithmetic')
def cli(tag,attempt):
    assert tag in TAGS and attempt.isalnum() and c.f.boot()==os.environ['EXPECTED_BOOT']
    path,digest,_=milestone(tag)
    dest=B/f'tail_actor_{tag}.json'
    if dest.exists():
        valid_record(tag,digest,dest)
        print('ALREADY_PASS',tag,sha(dest))
        return
    assert torch.cuda.is_available() and sha(path)==digest
    out=J/'tail_actor'/attempt/tag
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    with c.e.slot():
        b,actors,guard=c.restore(path,int(tag[1:])*1000,out)
        assert ACTOR in actors
        with guard(True,'tail_actor'):
            audit(b,tag,out)
    assert sha(path)==digest
    print('PASS',tag,sha(dest))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',nargs='?',choices=list(TAGS))
    ap.add_argument('attempt',nargs='?')
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    if a.check:check()
    elif a.tag and a.attempt:cli(a.tag,a.attempt)
    else:ap.error('supply tag and attempt or --check')

