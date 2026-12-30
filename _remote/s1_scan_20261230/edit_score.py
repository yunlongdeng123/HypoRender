#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Fixed-support CPU audit for Scene065 paired edits.

  python -IBu edit_score.py --test    # freeze the geometry-only support and test masks
  python -IBu edit_score.py           # score all identity/delete/left/right renders
  python -IBu edit_score.py --verify  # recompute, compare byte for byte, no writes

All regions depend only on the frozen plan, sensor observations and geometry.
RGB response measures intervention location and extent, not visual quality.
"""
from pathlib import Path
from collections import Counter
import itertools,math,sys,json,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import score_scan as sc
from score_scan import np,cv2,e,photo,CAMS
PLAN=sc.ROB/'edit_plan.json'
LOCK='6420e8c5998704185c120fc01af93917548aae53dcd20c865f1b01228d358f50'
R=photo.N/'runtime'
FRAMES=e.W/'s1_multiview_a9_20261204/data/frames.json'
DZ=R/'inputs/s1_dz.json'
ZPIN='22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627'
LASER=e.W/'s1_mask_roster_20261230/laser'
LPIN='26d91761f21d49018362b7451190b7daf3dc5b39db76ec8dac8d17705a587916'
STATIC=FRAMES.parent/'lidar_fast/receipt.json'
SPIN='7b8532c97c30a49e11ef3ab6b1ae3ede54ef8358d02ef158290d4216bff5ee66'
EDITS=sc.ROOT/'edits'
OUT=sc.ROOT/'score'
TRIAL='S10'
TAGS=('I10','Omni40',TRIAL)
OPS=('identity','delete','left','right')
GRID=(320,480)
TEST=HERE/'edit_test.json'
BITS=np.array(list(itertools.product(*[[-1,1]]*3)),float)
FOOT=BITS[BITS[:,2]==-1]
def save(p,d,verify):
    data=(json.dumps(d,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n').encode()
    assert p.resolve()==p and (p==TEST or p.parent==OUT)
    if 'rows' not in p.name:assert len(data)<500000
    if verify:assert p.read_bytes()==data,p
    else:
        photo.resources()
        if p==TEST and p.exists():assert p.read_bytes()==data,'Frozen support differs'
        else:
            tmp=OUT/(p.name+'.partial')
            assert not tmp.is_symlink()
            tmp.write_bytes(data)
            tmp.replace(p)
    return e.digest(data)
def load_setup():
    photo.resources()
    assert e.sha(PLAN)==LOCK
    d=e.read(PLAN)
    assert d['actor_views']==210 and len(d['requests'])==14 and tuple(d['operations'])==OPS
    assert e.sha(FRAMES)==d['bindings']['frames'] and e.sha(DZ)==ZPIN
    assert e.sha(R/'views.json')==d['bindings']['views']
    assert e.sha(photo.MASK/'manifest.json')==d['bindings']['masks']==photo.MASKS
    assert e.sha(sc.ROB/'common.json')==d['reconstruction']['reference']
    assert e.sha(photo.N/'delete_plan.json')==d['bindings']['anchors']
    assert e.sha(sc.ROB/'comparison_plan.py')==d['bindings']['script']
    common=e.read(sc.ROB/'common.json')['mapping']['common']
    assert set(common)=={r['actor'] for r in d['requests']}
    assert e.sha(LASER/'index.json')==LPIN
    assert e.sha(STATIC)==SPIN and 'nearest static return' in e.read(STATIC)['depth']
    frames=e.read(FRAMES);views={(v['raw'],v['camera']):v for v in e.read(R/'views.json')}
    objects=[{q['track_id']:q for q in f['objects']} for f in frames]
    data=dict(plan=d,laser=e.read(LASER/'index.json')['files'],frames=frames,objects=objects,views=views,dz=e.read(DZ)['dz_m'],scene=photo.check_inputs())
    for q in d['requests']:
        assert q['ours_owner']==int(q['actor'][1:])+1
        assert q['track'] in objects[q['anchor']['raw']]
        a,b=[np.asarray(q['offsets_world_m'][op]) for op in ('left','right')]
        assert abs(np.linalg.norm(a)-.75)<1e-10 and np.linalg.norm(a+b)<1e-10
        assert len(q['keys'])==15
    return data

def measured(data,t,track):
    row=data['frames'][t]
    q=data['objects'][t][track]
    E=np.array(row['T_world_from_ego'])
    p=np.array(q['center_vehicle']);yaw=q['heading_vehicle']
    c,s=math.cos(yaw),math.sin(yaw)
    axes=E[:3,:3]@np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    xyz=E[:3,:3]@p+E[:3,3]
    offset=.1*(.5-math.atan2(p[1],p[0])/(2*math.pi))
    return xyz,axes,np.asarray(q['dimensions'])/2,offset
def exposure_box(data,v,track):
    t=v['raw'];p,A,h,off=measured(data,t,track)
    delta=v['timestamp_s']-v['frame_timestamp_us']*1.e-6-off
    if abs(delta)<1.e-10:return p,A,h,True
    other=t+(1 if delta>0 else -1)
    if 0<=other<199 and track in data['objects'][other]:
        z,U,_,t1=measured(data,other,track)
        dt=(data['frames'][other]['timestamp_us']-v['frame_timestamp_us'])*1.e-6
        if abs(abs(dt)-.1)<.005 and abs(dt+t1-off)>1.e-6:
            w=delta/(dt+t1-off)
            if 0<=w<=1:
                # Interpolate attitude on SO(3), dimensions from the current observation.
                omega=cv2.Rodrigues(A.T@U)[0]
                return p*(1-w)+z*w,A@cv2.Rodrigues(omega*w)[0],h,True
    return p,A,h,False

def camera(data,v):
    P=np.asarray(v['T_source_world_from_camera'],float)
    P[2,3]-=data['dz'][v['raw']]
    return P[:3,3],P[:3,:3],np.asarray(v['K'],float)
def project(points,cam):
    t,U,K=cam
    p=(points-t)@U
    xy=(p@K.T)
    return xy[:,:2]/np.maximum(p[:,2:],1.e-6),p[:,2]
def polygon(xyz,cam):
    uv,z=project(xyz,cam)
    image=np.zeros(GRID,np.uint8)
    if z.min()<=.1:return image.astype(bool),False
    hull=cv2.convexHull(np.rint(uv).astype(np.int32))
    cv2.fillConvexPoly(image,hull,1)
    return image>0,bool(np.all((uv>=0)&(uv<np.array([480.,320.]))))
def collide(a,b):
    # Separating axis test for oriented 3-D boxes including roll and pitch.
    p,A,h=a;q,B,g=b
    axes=np.vstack((A.T,B.T,np.cross(A.T[:,None,:],B.T[None,:,:]).reshape(-1,3)))
    axes=axes[np.linalg.norm(axes,axis=1)>1.e-8]
    return bool(np.all(np.abs(axes@(p-q)) < np.abs(axes@A)@h+np.abs(axes@B)@g))
def hit_rays(mask,box,cam):
    # Ray-box intersection for each observed owner pixel. The plane coordinates
    # follow K at 480. Reject misses instead of extending the rectangle.
    p,A,h=box;t,U,K=cam
    y,x=np.nonzero(mask)
    origins=(t-p)@A
    rays=np.stack((x,y,np.ones_like(x)),1)@np.linalg.inv(K).T@U.T
    d=rays@A
    d=np.where(np.abs(d)>1.e-10,d,1.e-10)
    a,b=(-h-origins)/d,(h-origins)/d
    near=np.minimum(a,b).max(1);far=np.maximum(a,b).min(1)
    ok=(near>.1)&(far>=near)
    return y[ok],x[ok],rays[ok],near[ok],far[ok]
def morph(a,k,erode=False):
    fn=cv2.erode if erode else cv2.dilate
    return fn(a.astype('u1'),np.ones((k,k),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=int(erode))!=0
def up(a):return a.repeat(2,0).repeat(2,1)
def sensor(data,key):
    v=data['views'][key];row=data['scene']['index'][key]
    m=photo.MASK/row['file']
    assert e.sha(m)==row['sha256']==v['input_sha256']['quality']
    with np.load(m,allow_pickle=False) as z:ids=z['physical']
    for k in ('depth','semantic'):
        assert e.sha(v[k])==v['input_sha256'][k]
    with np.load(v['depth'],allow_pickle=False) as z:depth=z['depth']
    sem=np.load(v['semantic'],allow_pickle=False)
    valid=data['scene']['valid'][v['camera']]
    assert sem.shape==ids.shape==depth.shape==GRID and np.isfinite(depth).all()
    return ids,sem,depth,valid
def moved_support(cam,shift,cloud,depth,ids,valid,source):
    # Conservatively reject target pixels with a closer measured surface or
    # another/unknown owner. Only the newly occupied part is scored.
    uv,z=project(cloud+shift,cam)
    uv=np.rint(uv).astype('i8')
    use=(z>.1)&np.all((uv>=0)&(uv<[480,320]),axis=1)
    raster=np.full(GRID,np.inf,np.float32)
    np.minimum.at(raster,(uv[use,1],uv[use,0]),z[use])
    projected=np.isfinite(raster)
    entered=projected&~morph(source,3)
    inside=entered&valid
    static=inside&(ids==0)
    # Compare the nearest finite neighbor to this target z. Do not count sparse
    # absence of a depth sample as positive evidence of free space.
    minimum=cv2.erode(np.where((depth>0)&~source,depth,1.e5).astype('f'),np.ones((3,3),'u1'))
    obscured=static&(minimum<raster-.35)
    allowed=static&~obscured
    ok=allowed&(minimum<1.e4)
    return allowed,ok,dict(projected=int(projected.sum()),entered=int(entered.sum()),
        invalid=int((entered&~valid).sum()),other_or_unknown=int((inside&~static).sum()),
        depth_blocked=int(obscured.sum()),no_local_depth=int((allowed&~ok).sum()),
        depth_supported=int(ok.sum()))
def repeated_static(data,key,cam,depth,core,sy,sx,far):
    # Only sparse static returns measured behind an observed owner. Project
    # those returns into independent times with a new visible static hit.
    # Evidence is approximate (sensor rounding, light and viewpoint change).
    i,c=key
    support=core[sy,sx]&(depth[sy,sx]>far+.35)
    y,x=sy[support],sx[support]
    z=depth[y,x]
    t,U,K=cam
    xyz=(np.stack((x,y,np.ones_like(x)),1)@np.linalg.inv(K).T*z[:,None])@U.T+t
    matched=[]
    if len(z):
        for step in (-24,-16,-10,-6,-3,3,6,10,16,24):
            k=(i+step,c)
            if k not in data['views']:continue
            uv,dep=project(xyz,camera(data,data['views'][k]))
            uv=np.rint(uv).astype('i8')
            chosen=(dep>.1)&np.all((uv>=1)&(uv<[479,319]),axis=1)
            if not chosen.any():continue
            ids,sem,d,valid=sensor(data,k)
            available=morph((ids==0)&(sem<=9)&valid[::2,::2],3,True)
            near=cv2.erode(np.where(d>0,d,1.e5).astype('f'),np.ones((3,3),'u1'))
            # A measured depth at the exact target cell plus a local
            # z-buffer test protect the cross-time visibility check.
            j=np.flatnonzero(chosen)
            u,v=uv[j].T
            tol=.25+.01*dep[j]
            ok=available[v,u]&(np.abs(d[v,u]-dep[j])<tol)&(near[v,u]>=dep[j]-tol)
            if not ok.any():continue
            rgb=e.gt_at(data['scene'],k)
            sample=np.full((len(z),3),-1,np.int16)
            sample[j[ok]]=rgb[2*v[ok],2*u[ok]]
            matched.append((k[0],sample))
    votes=np.stack([s for _,s in matched]) if matched else np.full((1,len(z),3),-1,np.int16)
    have=votes[:,:,0]>=0
    count=have.sum(0)
    multiple=count>=2
    spread=np.max(votes,0)-np.min(np.where(have[:,:,None],votes,256),0)
    good=multiple&(spread.max(1)<=32)
    color=np.rint(np.where(have[:,:,None],votes,0).sum(0)[good]/count[good,None]).astype('u1')
    # Scores for sparse witnesses use actual sampled 960 centers, not the
    # four neighboring cells from a repeated class mask.
    idx=(2*y[good]*960+2*x[good]).astype('i4')
    evidence=dict(queried=int(core.sum()),behind=len(z),observed=int((count>0).sum()),
        two_times=int(multiple.sum()),stable=len(idx),times=[i for i,_ in matched],
        support=e.digest(idx.tobytes()+color.tobytes()+votes.tobytes()))
    return idx,color,evidence

def geometry(data,req,key):
    i,c=key['raw'],key['camera'];v=data['views'][i,c]
    cam=camera(data,v)
    ids,sem,depth,valid=sensor(data,(i,c))
    low=valid[::2,::2]
    actor=req['actor'];owner=req['ours_owner']
    source=ids==owner
    assert int(source.sum())==key['mask_480'],(actor,i,c,int(source.sum()),key['mask_480'])
    core=morph(source,5,True)&low
    if core.sum()<8:core[:]=False
    p,A,h,synced=exposure_box(data,v,req['track'])
    full,entire=polygon(p+(BITS*h)@A.T,cam)
    base_ground,_=polygon(p+(FOOT*h)@A.T,cam)
    other=(ids>0)&(ids<255)&~source
    road=(sem==0)&(ids==0)&low
    old_ring=morph(base_ground,13)&~morph(source,3)&road
    sy,sx,rays,front,far=hit_rays(source&low,(p,A,h),cam)
    # lidar_fast contains static returns exclusively. Vehicle depth comes
    # from the independent, nearest per-track physical projection cache.
    path=LASER/f'{i:03}_{CAMS.index(c)}.npz'
    assert e.sha(path)==data['laser'][path.name]
    dynamic=np.zeros(GRID,np.float32)
    blocker=np.full(GRID,np.inf,np.float32)
    with np.load(path,allow_pickle=False) as f:
        mask=f['ev_track']==owner
        x,y,z=f['ev_x'],f['ev_y'],f['ev_z']
        dynamic[y[mask],x[mask]]=z[mask]
        np.minimum.at(blocker,(y[~mask],x[~mask]),z[~mask])
    d=dynamic[sy,sx]
    support=(d>0)&(d>=front-.25)&(d<=far+.25)
    nearest=np.minimum(np.where(depth>0,depth,np.inf),blocker)
    nearest=np.where(np.isfinite(nearest),nearest,0).astype('f')
    # Prefer observed surfaces consistent with the box. Unobserved rays use
    # the box intersection solely to locate candidate response regions.
    cloud=cam[0]+rays*np.where(support,d,front)[:,None]
    nearby=[]
    for track in data['objects'][i]:
        if track==req['track']:continue
        q,B,g,_=exposure_box(data,v,track)
        if np.linalg.norm(q-p)<np.linalg.norm(h)+np.linalg.norm(g)+.76:nearby.append((q,B,g))
    status='no_label' if not source.any() else ('below_128' if key['mask_480']<128 else
             ('no_core' if not core.any() else 'supported'))
    if not full.any() and status=='no_label':status='offscreen'
    assert not np.any(core&~source)
    row=dict(actor=actor,raw=i,camera=c,visibility=status,mask_480=key['mask_480'],
             core_480=int(core.sum()),box_hits=len(sy),depth_hits=int(support.sum()),
             exposure_bracket=synced,whole_box_in_frame=entire,ops={})
    modes={}
    widx,color,row['witness']=repeated_static(data,(i,c),cam,depth,core,sy,sx,far)
    for op in OPS[1:]:
        move=op!='delete'
        if move:
            shift=np.array(req['offsets_world_m'][op])
            destination,complete=polygon(p+shift+(BITS*h)@A.T,cam)
            footprint,_=polygon(p+shift+(FOOT*h)@A.T,cam)
            overlap=any(collide((p+shift,A,h),q) for q in nearby)
            target,sure,counts=moved_support(cam,shift,cloud,nearest,ids,low,source)
            contact=morph(footprint,13)&road&~morph(source|target,3)
            old_only=old_ring&~morph(footprint,13)
            new_only=contact&~morph(base_ground,13)
            street=footprint&low&(ids==0)&(sem<=9)
            ratio=float((road&street).sum()/street.sum()) if street.sum()>=8 else None
            terrain='unobserved' if ratio is None else ('road_proxy' if ratio>=.5 else 'offroad_proxy')
            expected,depths=project(np.stack((p,p+shift)),cam)
            offset=(2*(expected[1]-expected[0])).tolist() if depths.min()>.1 else None
            entering=int(target.sum())>=8 and synced and status=='supported'
            screen='offscreen' if not (destination&low).any() else (
               'all_corners' if complete and np.all(low[destination]) else 'clipped')
            changes=dict(intersects_box=overlap,terrain=terrain,road_fraction=ratio,screen=screen,
                         center_delta_px=offset,flow=counts,projected_support=entering)
        else:
            destination=footprint=target=sure=new_only=np.zeros_like(source)
            old_only=old_ring
            changes={}
        clean_source=core&~morph(destination,5)
        if move and not synced:clean_source=np.zeros_like(core)
        if not move:assert np.array_equal(core,clean_source)
        # Other-vehicle and distant regions exclude both projected volumes and
        # the observed original mask. The full hull is never a positive target.
        band=morph(full|destination|source|target,13)
        outside=low&~band
        regions=dict(source=clean_source,other=other&outside,static=(ids==0)&outside,
                     old_road=old_only&~morph(target,3))
        if move:
            regions.update(target=target,target_depth=sure,new_road=new_only)
            if not synced:
                for k in ('target','target_depth','new_road','old_road'):regions[k]=np.zeros_like(source)
        assert not np.any(regions['source']&(regions['other']|regions.get('target',False)))
        indices={};digest={}
        for name,area in regions.items():
            assert not np.any(area&~low)
            mask=up(area)&valid
            idx=np.flatnonzero(mask).astype('i4')
            indices[name]=idx
            digest[name]={'pixels':len(idx),'hash':e.digest(idx.tobytes())}
        if move:
            assert not np.any(sure&~target)
            assert counts['entered']==sum(counts[n] for n in ('invalid','other_or_unknown','depth_blocked',
                                                                'no_local_depth','depth_supported'))
        keep=np.isin(widx,indices['source'],assume_unique=True)
        indices['reveal']=(widx[keep],color[keep])
        digest['reveal']={'pixels':int(keep.sum()),'hash':e.digest(widx[keep].tobytes()+color[keep].tobytes())}
        row['ops'][op]=dict(**changes,regions=digest)
        modes[op]=indices
    return row,modes

def read_exports(data):
    roots={'I10':photo.N/'F10','Omni40':e.WORK/'Omni40','S10':sc.ROOT/'F10'}
    exports={};proof={}
    plan=data['plan'];expected={(q['actor'],k['raw'],k['camera']) for q in plan['requests'] for k in q['keys']}
    assert len(expected)==210
    for tag in TAGS:
        mp=EDITS/tag/'manifest.json';m=e.read(mp)
        assert m['status']=='PASS' and m['model']==tag and m['plan']==LOCK
        assert m['grid']==[960,640] and tuple(m['operations'])==OPS
        base=roots[tag]/'manifest.json';orig=e.read(base)
        assert m['checkpoint']==orig['checkpoint'] and orig['status']=='PASS' and e.sha(base)==m['source_manifest']
        assert m.get('optimizer_updates',m.get('updates'))==0
        if tag=='Omni40':
            assert m['step']==40000 and not m['separate_shadow_control']
        else:
            assert m['step']==10000 and m['updates']==0
        assert orig['views']==597 and orig['step']==(40000 if tag=='Omni40' else 10000)
        if tag=='I10':assert m['checkpoint']==plan['bindings']['ours']
        if tag=='Omni40':assert m['checkpoint']==plan['bindings']['omni']
        if tag=='S10':
            assert orig['views_sha']==plan['bindings']['views']
            assert Path(orig['checkpoint_path']).resolve().is_relative_to(sc.ROOT)
        e.validate_rows(orig,e.ALL,data['scene'])
        rows={(r['actor'],r['raw'],r['camera']):r for r in m['rows']}
        assert len(rows)==len(m['rows']) and set(rows)==expected
        assert all(set(v['sha256'])==set(OPS) for v in rows.values())
        lookup={x['actor']:x for x in plan['requests']}
        for row in rows.values():
            a=lookup[row['actor']]
            assert row['track']==a['track']
            if tag=='Omni40':
                assert row['rigid_node']==a['omni_rigid_node']
                assert m['actors'][row['actor']]['offsets_world_m']==a['offsets_world_m']
            else:
                assert row['code']==a['ours_owner'] and row['metrics']['delete']['owner_mass']==0
                for op in ('left','right'):
                    assert row['metrics'][op]['delta_world_m']==a['offsets_world_m'][op]
        exports[tag]=dict(root=roots[tag],source=orig['files'],rows=rows)
        proof[tag]=dict(checkpoint=m['checkpoint'],manifest=e.sha(mp),source_manifest=e.sha(base))
    assert len(set(p['checkpoint'] for p in proof.values()))==3
    return exports,proof

def renders(row,tag,src):
    a,i,c=row['actor'],row['raw'],row['camera']
    rec=src['rows'][a,i,c];folder=EDITS/tag/a/f'{i:03}_{c}'
    if 'mask_480' in rec:assert rec['mask_480']==row['mask_480']
    imgs={op:e.image(folder/(op+'.png'),rec['sha256'][op],pixels=rec['rgb'].get(op) if isinstance(rec.get('rgb'),dict) else None) for op in OPS}
    fn=e.filename((i,c));entry=src['source'][fn]
    orig=e.image(src['root']/fn,entry['native'],pixels=entry['rgb'])
    delta=cv2.absdiff(imgs['identity'],orig)
    replay=dict(mae=float(delta.mean()),peak=int(delta.max()))
    assert replay['mae']==rec['replay']['mae']
    assert replay['peak']<=2 and replay['mae']<.01,(tag,a,i,c,replay)
    return imgs,replay
def difference(a,b):
    return cv2.absdiff(a,b).reshape(-1,3).sum(1,dtype=np.int16)
def movement(im,idx,shared=None):
    identity,deleted=im['identity'],im['delete']
    response={}
    delete=difference(identity,deleted)
    for op in OPS[1:]:
        changes=delete if op=='delete' else difference(im[op],identity)
        values=response[op]={}
        for name,px in idx[op].items():
            if name=='reveal':
                target,colors=px
                values[name]=None
                if len(target)>=8:
                    def mae(key):
                        return float(np.abs(im[key].reshape(-1,3)[target].astype('i2')-colors).mean())
                    before=mae('identity');after=mae(op)
                    values[name]=dict(pixels=len(target),identity_mae=before,edited_mae=after,
                                      delta_vs_identity=after-before)
                continue
            if len(px)<32:
                values[name]=None
                continue
            delta=changes[px]
            metric=values[name]=dict(pixels=len(px),mae=float(delta.mean()/3),
                unchanged_pct=float(100*np.mean(delta<=6)),changed_pct=float(100*np.mean(delta>=30)))
            if op!='delete' and name in ('source','target','target_depth'):
                diff=np.abs(im[op].reshape(-1,3)[px].astype('i2')-deleted.reshape(-1,3)[px]).sum(1)
                metric['vs_delete_mae']=float(diff.mean()/3)
                if name=='source':
                    eligible=(delete if shared is None else shared)[px]>=30
                    metric['delete_responsive']=int(eligible.sum())
                    metric['near_identity_pct']=float(100*np.mean((delta<diff)[eligible])) if eligible.sum()>=32 else None
            if name.endswith('_road'):
                # Signed luma response on observed road; no claim of shadow attribution.
                yc=np.array([.299,.587,.114])
                rgb=im[op].reshape(-1,3)[px].astype('i2')-identity.reshape(-1,3)[px]
                metric['delta_y']=float(rgb.mean(0)@yc)
    return response
def viewkey(r):
    return r['actor'],r['raw'],r['camera']
def count(data):
    return dict(Counter(data))
def limits(rows):
    result=dict(actor_views=len(rows),source=count(r['visibility'] for r in rows),
            exposure_without_bracket=sum(not r['exposure_bracket'] for r in rows),
            mask_pixels_480=sum(r['mask_480'] for r in rows),box_intersections=sum(r['box_hits'] for r in rows),
            measured_source_hits=sum(r['depth_hits'] for r in rows),
            static_witnesses={k:sum(r['witness'][k] for r in rows) for k in
                              ('queried','behind','observed','two_times','stable')},
            checks={})
    for op in OPS[1:]:
        records=[r['ops'][op] for r in rows]
        cell=result['checks'][op]=dict(views_with_support={key:sum(r['regions'][key]['pixels']>=(8 if key=='reveal' else 32) for r in records)
                                      for key in records[0]['regions']})
        cell['eligible_source_views']={k:sum(r['visibility']=='supported' and
                 r['ops'][op]['regions'][k]['pixels']>=(8 if k=='reveal' else 32) for r in rows)
                   for k in records[0]['regions']}
        if op=='delete':continue
        cell.update(collision_views=sum(r['intersects_box'] for r in records),
          terrain=count(r['terrain'] for r in records),screen=count(r['screen'] for r in records),
          projected_support=sum(r['projected_support'] for r in records),
          flow={k:sum(r['flow'][k] for r in records) for k in records[0]['flow']})
    return result

def summarize(rows,actors):
    # Shared observations for each scalar, then equal weight per represented car.
    specs={'source':['mae','unchanged_pct','vs_delete_mae','near_identity_pct'],
       'reveal':['identity_mae','edited_mae','delta_vs_identity'],'other':['mae','changed_pct'],'static':['mae','changed_pct'],
       'target':['mae','vs_delete_mae'],'target_depth':['mae','vs_delete_mae'],
       'old_road':['delta_y','mae'],'new_road':['delta_y','mae']}
    def collect(active,op,region,field):
        by={a:[] for a in actors}
        for r in active:
            records=[r['models'][tag]['ops'][op][region] for tag in TAGS]
            if any(not s or s.get(field) is None for s in records):continue
            assert len({s['pixels'] for s in records})==1
            if field=='near_identity_pct':assert len({s['delete_responsive'] for s in records})==1
            by[r['actor']].append([s[field] for s in records])
        vals={a:np.mean(v,axis=0) for a,v in by.items() if v}
        point=np.mean(list(vals.values()),axis=0) if vals else None
        def report(v):
            return dict(models=dict(zip(TAGS,v.tolist())),S10_minus_I10=float(v[2]-v[0]),
                        S10_minus_Omni40=float(v[2]-v[1]))
        return dict(observations=sum(map(len,by.values())),actors=len(vals),denominator=len(active),
            equal_actors=report(point) if vals else None,
            by_actor={a:dict(n=len(by[a]),means=dict(zip(TAGS,v.tolist()))) for a,v in vals.items()})
    result={}
    for op in OPS[1:]:
        base=[r for r in rows if r['visibility']=='supported']
        modes=result[op]={}
        for region in rows[0]['ops'][op]['regions']:
            for field in specs[region]:
                if op=='delete' and field in ('vs_delete_mae','near_identity_pct'):continue
                name=region+'_'+field
                modes[name]=collect(base,op,region,field)
        if op!='delete':
            # A strict slice only: no overlap with another annotated box,
            # observed road under the projected footprint, visible target.
            strict=[r for r in base if r['ops'][op]['projected_support'] and
               r['ops'][op]['terrain']=='road_proxy' and not r['ops'][op]['intersects_box']
               and r['ops'][op]['screen']=='all_corners']
            for region in ('source','target_depth','other'):
                modes['strict_'+region+'_mae']=collect(strict,op,region,'mae')
        for region in ('static','other'):
            hidden=[r for r in rows if r['visibility'] in ('offscreen','no_label')]
            modes['no_source_'+region+'_mae']=collect(hidden,op,region,'mae')
    return result

def internal_controls(rows,exports,actors):
    # Same-system diagnostics only. Omni40 has no optical owner channel
    # or single-caster shadow switch. Never synthesize a zero comparator.
    tags=('I10','S10')
    out={'scope':'I10 and S10 only. Omnire has no equivalent owner channel or matched caster switch.',
         'units':'8-bit darkening under a one-caster ablation, opacity mass inside the source, and 960-grid offsets.'}
    for op in ('identity','left','right'):
        cells={}
        for r in rows:
            if r['visibility']!='supported':continue
            if op!='identity' and not r['ops'][op]['projected_support']:continue
            metrics={}
            for tag in tags:
                v=exports[tag]['rows'][viewkey(r)]['metrics']
                assert v['delete']['shadow']['mode']=='caster_removed_with_target'
                q=v[op];b=v['identity'];z=q['shadow']
                assert z['mode']=='same_geometry_exclude_one_caster'
                m=dict(shadow_mean=255*z['mean'],shadow_peak=255*z['peak'],
                   pixels_darkened=z['pixels_ge_1_255'],owner_inside_source=q['owner_mean'],
                   owner_mass=q['owner_mass'])
                if z['distant'] is not None:m['shadow_distant']=255*z['distant']
                if op!='identity' and min(q['owner_pixels'],b['owner_pixels'])>=32:
                    offset=np.asarray(r['ops'][op]['center_delta_px'])
                    if offset.shape==(2,) and q['owner_xy'] and b['owner_xy']:
                        measured=np.subtract(q['owner_xy'],b['owner_xy'])
                        m['centroid_displacement_error_px']=float(np.linalg.norm(measured-offset))
                    if z['xy'] and b['shadow']['xy'] and offset.shape==(2,):
                        shift=np.subtract(z['xy'],b['shadow']['xy'])
                        m['shadow_centroid_displacement_px']=float(np.linalg.norm(shift))
                metrics[tag]=m
            for k in set(metrics['I10'])&set(metrics['S10']):
                pair=[metrics[t][k] for t in tags]
                if None not in pair:
                    cells.setdefault(k,{}).setdefault(r['actor'],[]).append(pair)
        stats=out[op]={}
        for key,values in cells.items():
            means={a:np.mean(values[a],axis=0) for a in actors if a in values}
            avg=np.mean(list(means.values()),axis=0)
            stats[key]=dict(n=sum(map(len,values.values())),actors=len(means),
                equal_actors=dict(I10=float(avg[0]),S10=float(avg[1]),S10_minus_I10=float(avg[1]-avg[0])),
                by_actor={a:dict(n=len(values[a]),I10=float(v[0]),S10=float(v[1])) for a,v in means.items()})
    return out

def check():
    box=(np.zeros(3),np.eye(3),np.ones(3))
    assert collide(box,box)
    assert not collide(box,(np.array([2.,0.,0.]),*box[1:]))
    cam=(np.zeros(3),np.eye(3),np.array([[100.,0.,240.],[0.,100.,160.],[0.,0.,1.]]))
    mask=np.zeros(GRID,bool);mask[160,240]=True;mask[0,0]=True
    y,x,rays,near,far=hit_rays(mask,(np.array([0,0,5]),*box[1:]),cam)
    assert len(y)==1 and near[0]==4 and far[0]==6
    depth=np.zeros(GRID,np.float32)
    ids=np.zeros(GRID,np.uint8);valid=np.ones(GRID,bool)
    cloud=np.array([[0.,0.,5.]])
    def shift():return moved_support(cam,np.array([1.,0.,0.]),cloud,depth,ids,valid,mask)
    z,k,flow=shift()
    assert z[160,260] and not k.any() and flow['no_local_depth']==1
    depth[160,260]=2
    assert shift()[2]['depth_blocked']==1
    depth[160,260]=7
    assert shift()[1][160,260]
    ids[160,260]=255
    assert shift()[2]['other_or_unknown']==1
    ids[160,260]=4
    assert shift()[2]['other_or_unknown']==1
    valid[160,260]=False
    assert shift()[2]['invalid']==1
    imgs={k:np.full((10,10,3),55,np.uint8) for k in OPS}
    imgs['delete'][:4]=30;imgs['left'][:4]=30
    pixels={op:dict(source=np.arange(40),other=np.arange(40,100),static=np.arange(0)) for op in OPS[1:]}
    r=movement(imgs,pixels)
    assert r['delete']['source']['mae']==25 and r['delete']['other']['mae']==0 and r['delete']['static'] is None
    assert r['left']['source']['near_identity_pct']==0 and r['right']['source']['near_identity_pct']==100
    assert r['left']['source']['vs_delete_mae']==0
    assert movement(imgs,pixels,np.zeros(100,int))['right']['source']['near_identity_pct'] is None

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test',action='store_true',help='Freeze/check geometry only, no render or score')
    parser.add_argument('--verify',action='store_true',help='Recompute read-only and compare saved hashes')
    opt=parser.parse_args()
    check()
    data=load_setup()
    if not opt.verify:OUT.mkdir(exist_ok=True)
    assert OUT.resolve()==OUT and OUT.is_dir()
    if not opt.test:
        exports,proof=read_exports(data)
        frozen=e.read(TEST)
        assert frozen['status']=='SUPPORT_ONLY' and frozen['plan']==LOCK
    actors=[r['actor'] for r in data['plan']['requests']]
    rows=[];hashes={}
    for req in data['plan']['requests']:
        for k in req['keys']:
            row,indices=geometry(data,req,k)
            slug='%s_%03d_%s'%viewkey(row)
            hashes[slug]=sc.seal(row)
            if not opt.test:
                assert frozen['geometry'][slug]==hashes[slug]
                all_imgs={};row['models']={}
                for name in TAGS:
                    all_imgs[name],replay=renders(row,name,exports[name])
                    row['models'][name]=dict(replay=replay)
                shared=np.minimum.reduce([difference(x['identity'],x['delete']) for x in all_imgs.values()])
                for name in TAGS:
                    row['models'][name]['ops']=movement(all_imgs[name],indices,shared)
                del all_imgs,shared
            del indices
            rows.append(row)
        print(req['actor'],len(rows),photo.resources(),flush=True)
    assert len(hashes)==len(rows)==210
    support=dict(status='SUPPORT_ONLY',production=False,plan=LOCK,geometry=hashes,
          bindings=dict(frame=data['plan']['bindings']['frames'],laser=LPIN,static=SPIN,dz=ZPIN,mask=photo.MASKS,views=e.sha(R/'views.json')),
          samples=limits(rows),by_actor={a:limits([r for r in rows if r['actor']==a]) for a in actors},
          by_camera={c:limits([r for r in rows if r['camera']==c]) for c in CAMS},
          tests=['paired_source','oriented_collision','ray_hit','occlusion','other_owner','unknown_owner',
                 'outside','shared_ghost_denominator','empty_unsupported','sparse_movement','geometry_lock'])
    if opt.test:
        sig=save(TEST,support,opt.verify)
        print('SUPPORT_ONLY',sig,support['samples']);return
    assert support==frozen
    ledger=save(OUT/'edit_rows.json',dict(plan=LOCK,manifests=proof,rows=rows),opt.verify)
    result=dict(status='PAIRED_RGB_RESPONSE',production=True,models=TAGS,
          provenance=dict(plan=LOCK,freeze=e.sha(TEST),manifests=proof,ledger=ledger,script=e.sha(__file__)),
          support=support['samples'],by_actor=support['by_actor'],by_camera=support['by_camera'],paired=summarize(rows,actors),
          caster_controls=internal_controls(rows,exports,actors),
          replay={tag:dict(mean_mae=float(np.mean([r['models'][tag]['replay']['mae'] for r in rows])),
                 max_peak=max(r['models'][tag]['replay']['peak'] for r in rows)) for tag in TAGS},
          definitions=[
            '14 common tracks, 5 times and 3 cameras each. Identity, delete, left and right use each model own replay.',
            'Primary source support >=128 mask pixels at 480 and >=8 after 5x5 erosion. Common optical validity at 960.',
            'At least 32 valid pixels per response, or eight independently matched static witnesses. Report all contributing counts. Average observations per car then cars equally.',
            'Source excludes projected shifted box and two-pixel margin at 480. Unchanged = RGB MAE <=2/255.',
            'For movements near_identity_pct measures pixels closer to original than deletion among shared delete responses >=10/255.',
            'Target projects first box surface or compatible observed depth along original identity rays. Excludes border, other owners, unknown and nearer depth.',
            'Target_depth additionally requires a local measured depth. Other and static exclude six-pixel dilation of both boxes and source.',
            'Changed = RGB MAE >=10/255. MAE and signed road luminance use 8-bit levels. Left and right offsets stay fixed in world space.',
            'Strict stress slice uses all corners on screen, clear annotated boxes, observed road-majority footprint and target support.',
            'Reveal proxy: static return behind source core and box, exact-cell depth agreement in at least two other times, channel span <=32.',
            'Road rings are disjoint projected footprint neighborhoods on observed semantic road. Luminance changes need qualitative shadow inspection.'],
          limitations=['No counterfactual GT, cross-time static references are sparse and approximate, no shadow ground truth. No quality ranking by change magnitude.',
              'Depth, road, boxes and occupancy are eligibility proxies. Unobserved road, occlusion and collision are not traffic safety labels.',
              'No shared causal shadow control or alpha for all methods. Shadow attribution and realism are qualitative.'])
    digest=save(OUT/'edit_summary.json',result,opt.verify)
    print(result['status'],digest,ledger,flush=True)
if __name__=='__main__':main()

