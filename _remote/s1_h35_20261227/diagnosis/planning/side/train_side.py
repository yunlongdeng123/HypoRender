"""Side vehicle LiDAR feasibility, no trained model, no label/camera writes.
Use /root/autodl-tmp/envs/hyporender-cpu/bin/python -Bu train_side.py
"""
from pathlib import Path
import io,sys,os,hashlib,struct,resource,json,inspect
from collections import Counter
assert __debug__
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
resource.setrlimit(resource.RLIMIT_AS,(1280<<20,resource.getrlimit(resource.RLIMIT_AS)[1]))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
B=H.parents[2];A=B.parent
C=A/'scene065_consistency_20261221'
sys.path.insert(0,str(C))
import geometry as g
import numpy as np, cv2
cv2.setNumThreads(1)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def scalar(mask):return int(mask.sum())
assert sha(g.__file__)=='81b235429bf73e04cfbed89c0a15d91a208c5e9be436278b991c37491aab77cf'
J=g.W/B.name;R=J/'coord/D/runtime'
cfg=g.read(R/'config_C.json')
actors=cfg['dynamic_actor_ids']
roster=g.read(R/'evidence/actor_roster.json')
assert set(actors)==set(g.aliases)
assert all(roster[str(t)]==g.candidates['aliases'][g.aliases[t]] for t in actors)
assert sha(cfg['front3_views'])==cfg['front3_views_sha256']=='e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b'
views={(v['raw'],v['camera']):v for v in g.read(cfg['front3_views'])}
shift=g.read(J/'coord/scene/offsets.json','22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627')
train=[i for i in range(199) if i%5!=4]
assert train==shift['train_raw'] and len(train)==160
T=np.loadtxt(R/'inputs/transform_matrix.txt');fac=float(np.linalg.norm(T[:3,0]))
assert abs(fac*cfg['editable_raster_unit_scale']-1)<1e-6
log=J/'scale_z/20000/run/steps.jsonl'
visits=Counter()
with log.open() as f:
    for line in f:
        v=json.loads(line);visits[v['raw'],v['camera_name']]+=1
assert set(visits)=={(i,cam) for i in train for cam in g.CAM.values()}
legacy=A/'s1_side_audit_20261225/records/transfer.json'
expected=g.read(legacy,'9aa6d0a19a587ac7deca3cccca5f8a8b3ff97bee9263aea7c050673f0331b2ce')['train_depth']
meta_path=g.S/'data/lidar_fast/receipt.json'
meta=g.read(meta_path)
assert 'nearest static return' in meta['depth'] and meta['dynamic_box_exclusion_margin_m']==.2
path=Path(g.read(g.S/'data/receipt.json')['source'])
src=inspect.getsource(g.project).split('    seg=support')[0]
assert src.endswith("    visible&=cv2.erode(support(v,'valid'),kernel)[ty,tx]>0\n")
# Preserve the exact legacy visibility and motion. Use pre-crop native UV for
# training; retain the old crop for bitwise support comparison.
src=src.replace('    good&=((canvas', '    native_good=good.copy()\n    good&=((canvas')
assert src.count('native_good')==1
src=src.replace('    rawuv=np.zeros', '    old=good.copy()\n    good=native_good\n    rawuv=np.zeros')
tail="""    legacy=old[native_good]
    small=np.full((320,480),1e4,'f')
    np.minimum.at(small,(ty[legacy],tx[legacy]),z[legacy])
    historical=legacy&(z<=cv2.erode(small,kernel)[ty,tx]+.15+.025*z)&(err1<1.25)
    historical&=cv2.erode(support(v,'valid'),kernel)[ty,tx]>0
    return idx,tx,ty,z,historical,visible,uv[native_good],err1
"""
scope=dict(vars(g));exec(src+tail,scope)
project=scope['project']
def nearest(ids,pix,z):
    if len(ids)==0:return ids
    order=ids[np.lexsort((z[ids],pix[ids]))]
    return order[np.r_[True,np.diff(pix[order])!=0]]
def audit(raw,f,c,xyz,cp,beam,t,owner,velocity):
    name=g.CAM[c.name];ref=g.V[raw,name];v=views[raw,name]
    assert raw in train and visits[raw,name]>0
    assert all(v[k]==ref[k] for k in ('K','depth','semantic','valid','instance','timestamp_s','model_timestamp'))
    old=np.asarray(ref['T_source_world_from_camera'])
    new=np.asarray(v['T_source_world_from_camera'])
    shift3=np.array([0,0,shift['dz_m'][raw]])
    test=old.copy();test[:3,3]+=shift3
    np.testing.assert_allclose(new,test,atol=1e-10,rtol=0)
    seg=g.support(ref,'semantic');mask=g.support(ref,'instance')
    valid=g.support(ref,'valid')>0
    car=valid&np.isin(mask,actors)&np.isin(seg,np.arange(13,19))
    label=np.where(car,mask,0).astype('B')
    kernel=np.ones((3,3),'B')
    core=car&(cv2.erode(label,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)==label)&(cv2.dilate(label,kernel)==label)
    bg=valid&(mask==0)&(seg<=10)
    dep=np.load(io.BytesIO(g.check(v['depth'],ref['input_sha256']['depth'])))['depth']
    assert dep.shape==label.shape==(320,480) and np.isfinite(dep).all() and dep.min()>=0
    ix,x,y,z,hist,vis,uv,err=project(raw,f,c,xyz,cp,t,velocity)
    ids=owner[ix];pixel=y*480+x
    assert (np.floor(uv+.5).astype(int)==np.stack([x,y],1)).all()
    same=(label[y,x]==ids)&(ids>0)
    core_at=core[y,x]
    # Historical scorer keeps the nearest visible return only. The planning
    # variant ranks every return before any confidence or identity filter.
    hist_ids=nearest(np.flatnonzero(hist),pixel,z)
    comp=hist_ids[same[hist_ids]]
    h=dep[y[comp],x[comp]];dz=h-z[comp]
    legacy_count=[scalar(m) for m in [car,car&(dep>0),same&hist]]+[len(comp)]+[scalar(m) for m in [
        h>0,(h>0)&(dz>1),(h>0)&(dz< -1),core_at[comp],core_at[comp]&(h==0)]]
    full_ids=nearest(np.arange(len(z)),pixel,z)
    valid_ids=full_ids[vis[full_ids]]
    current=valid_ids[same[valid_ids]]
    assert len(np.unique(pixel[current]))==len(current)
    # Ambiguous or mixed owner at nearly the same depth and pre-existing
    # closer static evidence are left out of the conservative expansion.
    zbuf=np.full(480*320,1e4)
    zbuf[pixel[full_ids]]=z[full_ids]
    uncertain=(ids!=label[y,x])&((z-zbuf[pixel])<=.15+.025*z)
    mixed=np.zeros(480*320,bool);mixed[pixel[uncertain]]=True
    near_static=cv2.erode(np.where(dep>0,dep,np.float32(1e4)),kernel)
    ii=current
    uu=x[ii];vv=y[ii];zz=z[ii];dd=dep[vv,uu];oo=ids[ii]
    tol=.15+.025*zz
    nonzero=dd>0;agrees=nonzero&(abs(dd-zz)<=tol);behind=nonzero&(dd>zz+tol)
    early=nonzero&(dd<zz-tol)
    stable=core_at[ii]
    guard=(near_static[vv,uu]>=zz-tol)&~mixed[pixel[ii]]
    used=stable&guard
    assert (zz>1).all() and (zz<80).all() and (label[vv,uu]==oo).all()
    assert not np.any(bg[vv,uu]|~car[vv,uu])
    # Verify a hypothetical overlay in memory without writing any targets.
    base=np.where(car|bg,dep,np.float32(0.))
    alt=base.copy();alt[car]=0.;alt[vv[used],uu[used]]=zz[used]
    assert np.array_equal(base[~car],alt[~car])
    assert not (alt[~(car|bg)]>0).any()
    m=(zz.astype('f')*fac).astype('f')
    unit_peak=float(abs(m.astype(float)/fac-zz).max(initial=0))
    assert unit_peak<2e-5
    oldpts=(xyz[ix[ii]]-old[:3,3])@old[:3,:3]
    newpts=(xyz[ix[ii]]+shift3-new[:3,3])@new[:3,:3]
    projection_peak=float(abs(oldpts-newpts).max(initial=0))
    assert projection_peak<1e-9
    # Sampling convention diagnostic on the same projected returns.
    floor=np.floor(uv[ii]).astype(int)
    column,row=floor.T
    sampling=(label[row,column]==oo)&core[row,column]
    metrics={};masks={
      'nearest':np.ones(len(ii),bool),'empty':~nonzero,'old':nonzero,'already_good':agrees,
      'old_far':behind,'old_near':early,'far_gt1':nonzero&(dd>zz+1),
      'core':stable,'core_empty':stable&~nonzero,'core_mixed_return':stable&mixed[pixel[ii]],
      'core_static_nearer':stable&(near_static[vv,uu]<zz-tol),
      'guarded':used,'guarded_empty':used&~nonzero,'guarded_old_far':used&behind,
      'guarded_old_same':used&agrees,'guarded_old_near':used&early,'guarded_gt_1m':used&nonzero&(dd>zz+1),
      'guarded_floor_core':used&sampling,'guarded_floor_same_pixel':used&(column==uu)&(row==vv)}
    for tag in [0,*actors]:
        sub=(oo==tag) if tag else np.ones(len(ii),bool)
        occupied=(label==tag) if tag else car
        if tag and not occupied.any():continue
        r=Counter({k:scalar(a&sub) for k,a in masks.items()})
        r.update(dict(views=int(occupied.any()),views_with_returns=int(sub.any()),views_guarded=int((sub&used).any()),
            mask=scalar(occupied),mask_static_depth=scalar(occupied&(dep>0)),mask_core=scalar(occupied&core),
            mask_core_static_depth=scalar(occupied&core&(dep>0))))
        assert r['nearest']==r['empty']+r['already_good']+r['old_near']+r['old_far']
        assert r['guarded_old_near']==0
        metrics[g.aliases[tag] if tag else 'vehicle']=r
    assert sum(q['nearest'] for k,q in metrics.items() if k!='vehicle')==len(ii)
    flags=Counter(valid_all_owners=len(valid_ids),vehicle_hits=scalar(ids[valid_ids]>0),
         multibox=scalar(ids[valid_ids]<0),unassigned=scalar(ids[valid_ids]==0),
         visible_wrong_id=scalar((ids[valid_ids]>0)&(label[y[valid_ids],x[valid_ids]]>0)&~same[valid_ids]),
         background_supervised=scalar(bg&(dep>0)),archived_train_false=int(not v['train']),unchanged_bg=scalar(bg))
    return metrics,legacy_count,flags,unit_peak,projection_peak,zz[used],err[ii][used],(dd-zz)[nonzero]
def main(sample=False):
    info={}
    hashes=[Path(__file__),Path(g.__file__),R/'base_code/front3_data.py',R/'base_code/pair_losses.py',R/'engine/utils/paper_losses.py',
        R/'engine/utils/hybrid30k_losses.py',g.S/'code/prepare_lidar.py',g.S/'code/multiview.py',B.parent/'s1_side_audit_20261225/transfer.py',
        B.parent/'s1_side_audit_20261225/sampling.py',legacy,meta_path,Path(cfg['front3_views']),J/'coord/scene/offsets.json',R/'inputs/transform_matrix.txt',R/'config_C.json',log]
    assert 'keep&=~inside' in (g.S/'code/prepare_lidar.py').read_text()
    assert 'tracked_vehicle | static_background' in (R/'base_code/front3_data.py').read_text()
    assert 'sparse_inverse_depth_loss(depth,cam.pts_depth.cuda())' in (R/'base_code/pair_losses.py').read_text()
    # Direct TFRecord seeks for selected training times only. No held-out payload
    # is parsed, projected, included in a count or used as a reference.
    chosen=[36,50,80,162] if sample else train
    digest=hashlib.sha256()
    s={2:[],3:[]};observed=[]
    with path.open('rb') as f:
        for raw in chosen:
            a=meta['frames'][raw]
            assert a['raw']==raw and raw%5!=4
            crc=a['CRC32C']
            f.seek(crc['header_offset']);head=f.read(12)
            n=struct.unpack('<QI',head)[0]
            assert n==crc['payload_length'] and n<64_000_000
            block=f.read(n+4);assert len(block)==n+4
            digest.update(head+block)
            frame=g.pb.Frame.FromString(block[:-4]);del block
            assert frame.context.name==g.candidates['context_id']
            xyz,cp,beam,t=g.returns(frame,False)
            owner,vel=g.moving(frame,xyz)
            observed.append(raw)
            for c in frame.context.camera_calibrations:
                if c.name in s:s[c.name].append(audit(raw,frame,c,xyz,cp,beam,t,owner,vel))
            del frame,xyz,cp,beam,t,owner,vel
            if len(observed)%40==0:print('train',len(observed),'peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    assert observed==chosen
    for k,arr in s.items():
        name=g.CAM[k];assert len(arr)==len(chosen)
        replay=np.sum([r[1] for r in arr],0).tolist()
        if not sample:assert replay==expected[name]['vehicle']['count'],(name,replay,expected[name]['vehicle']['count'])
        groups={};per=[];flags=Counter()
        for raw,row in zip(chosen,arr):
            part=row[0];flags.update(row[2])
            for actor,m in part.items():groups.setdefault(actor,Counter()).update(m)
            m=part['vehicle']
            per.append([raw]+[m[k] for k in FIELDS])
        def quant(i):
            v=np.concatenate([r[i] for r in arr])
            return np.round(np.percentile(v,[.1,50,95,99.9]),6).tolist() if len(v) else None
        assert len(per)==len(chosen)
        info[name]=dict(groups=groups,legacy_counts_exact=replay,checks=flags,per_raw=per,
             meters_model_roundtrip_max_m=max(r[3] for r in arr),corrected_camera_invariance_max_m=max(r[4] for r in arr),
             guarded_depth_m=quant(5),guarded_cp_error_px=quant(6),existing_minus_real_m=quant(7))
        print(name,groups['vehicle'],flags,flush=True)
    combined=Counter()
    for c in info.values():combined.update(c['groups']['vehicle'])
    output=dict(train_frames=len(chosen),views=2*len(chosen),training_raw=chosen,cameras=info,combined=combined,
        model_units_per_m=fac,per_raw_columns=['raw']+FIELDS,source=str(path),source_training_sha256=digest.hexdigest(),
        pins={str(p):sha(p) for p in hashes},protocol=[
        'Only native train raws 0..198 excluding raw%5==4. Direct seeks to training payloads. Camera attachment follows native front train split, verified against Z15-20K observations. Old archive train flag was not the active sampler.',
        'Each camera uses TOP first returns, NLZ and CP checks, unique moving-box owner, per-point time, Brown undistortion, same rolling shutter and motion compensation used in registration. Every positive car pixel requires valid lens, body label in active track roster, and independent vehicle-class semantics.',
        'nearest: rank all native 480x320 in-grid projected returns by optical Z at floor(uv+.5), then require visibility within 0.15+0.025Z of the 3x3 nearest, CP error below 1.25 px, eroded valid lens and same vehicle identity. Count each pixel once. No 832x480 letterbox/crop restriction for planning. Archived crop/visibility-first counts are checked separately.',
        'empty: no positive static depth at a matched pixel. old_far/old_near: positive old depth outside tolerance. core: same accepted vehicle throughout 3x3. guarded: core excluding another owner within tolerance at this pixel and excluding any closer pre-existing static depth in 3x3 beyond tolerance. Counts overlap unless explicitly disjoint.',
        'guarded_floor_core and guarded_floor_same_pixel compare floor(uv) for the very same returns, not a retraining result or new alignment. Sensor pixel rounding and rendered pixel-centre convention should be regression-tested jointly.',
        'Meter optical Z stored once, scaled by norm(T[:3,0]) once for the inverse-depth loss. Per-frame world shift cancels in relative coordinates. Depth remains on 480x320 training grid. Never replace background, unknown labels or road objectives. In-memory clear-vehicle/overlay protected all other pixels and has no persistent output.',
        'Legacy counts ordered mask, mask_static_depth, matches_before_dedup, nearest, old, far_gt1, near_gt1, core, core_empty. Quantile vectors p0.1, p50, p95, p99.9. Model coverage and training improvement were not measured by this support audit.'])
    if not sample:
        p=H/'train_side.json'
        raw=(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n').encode()
        if p.exists():assert raw==p.read_bytes()
        else:
            with p.open('xb') as f:f.write(raw)
        print('OK',sha(p),len(raw),'peak_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
FIELDS=['mask','mask_static_depth','nearest','empty','old_far','old_near','core','guarded','guarded_empty']
if __name__=='__main__':main('--sample' in sys.argv)

