"""Sparse paired-beam attribution on the scene065 a3 track, CPU only.

CUDA_VISIBLE_DEVICES='' nice -n 19 /root/autodl-tmp/envs/hyporender-cpu/bin/python -IB attribution.py U10 V10 --write
Use additional U15/U20/U25 or V15/V20/V25 tags to append to attribution.json.
Without --write the JSON is sent to stdout. Existing tags must reproduce byte for byte.
"""
import argparse, hashlib, json, os, re, shutil, sys, tempfile
from pathlib import Path
if not __debug__:
    raise RuntimeError('Assertions required')
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
import cv2
import numpy as np
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
R=HERE.parent
W=Path('/root/autodl-tmp/_wsjob')
J={'U':W/'s1_vehicle_b6_20261229','V':W/'s1_vehicle_guarded_20261230'}
REFERENCE=W/'s1_registration_20261227/ref'
H=R/'s1_h35_20261227'
C=W/H.name/'coord'
D=C/'D/runtime'
VIEWS=C/'scene/views.json'
BENCH=R/'s1_vehicle_policy_20261230/benchmark'
CAL=W/'s1_multiview_a9_20261204/data/calibration.json'
ALIAS=R/'scene065_edit_20261213/candidates.json'
FRAMES=(69,74,79,84,89,94,99)
DELETE_FRAMES=(69,79,84,94)
CAM={1:'CAM_FRONT',3:'CAM_FRONT_RIGHT'}
TOL=1.e-5
PINS={
    REFERENCE/'index.json':'f71ccb29354ab63c8e0aa000785a88342a769c07f1357ee34d2fac77b5777c7f',
    R/'s1_registration_20261227/rays.py':'d8c8069aff623724ca30c03ad1d817dd78fb5eea8fa093b9885ef32cc247d687',
    H/'eval/capture.py':'61087bd50552d7af4eca7ad0fd411aeaf18ec50f7b98f4d861060f8ff4e1f2b4',
    H/'scale_z/views/capture.py':'8e2025823e2b6b05773c505004296cb21f9bb8585804f76c9d5ecb3e8a28ff04',
    H/'scale_z/views/bindings.py':'333d7c2627e55ca577ff3ac557a9f7cad0938451dc37e5d2b287ebebb4c6d51b',
    D/'base_code/pair_render.py':'252ece576d1b3d8574ccdb780685fb904c801791d5827d512602e1669c8978cc',
    D/'code/rendering.py':'ef666039431cf1a238acad2e4d85e92e5efb21e754386c668df70947a3728468',
    D/'config_C.json':'d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578',
    D/'evidence/actor_roster.json':'f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db',
    VIEWS:'e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b',
    CAL:'5b35e188afe80a86fb306733217b10af2e82eee7d3c18df21e7f368f0b04197a',
    ALIAS:'e6f26d43c74b1c50fa0b94be21f2fe8b97d015d942547ccd6d994002ce836e80',
    BENCH/'benchmark.py':'2e0e7d9aaadfa8c95ca390d72df0b2cd58d57a2037dd3d5656968af1d6a7a00a'}
KNOWN={'U10':'ab2b9ffbc75a4eb61ff4b0aaa3d271a5300e5e08a4afebcc34918da85b70007d',
       'V10':'acac0a15e480b67c35ed881053a15ec1c66ce85a71989d2bae900785f4cf65fb'}
PROTOCOL=[
    'a3 is physical owner 4. Each row pairs the same motion-compensated vehicle LiDAR beam in front and front-right. Count beams, not silhouettes.',
    'Primary sample floor(uv + 0.5) on 960x640. Floor(uv) sensitivity is separate. Historical eligible pairs require >=30 jointly valid patches. Frame 099 is exploratory.',
    'Mean front-to-back weights: a3 owner feature, static feature, other dynamic residual alpha-owner-static, environment 1-alpha. These include occlusion. They are not RGB energy fractions.',
    'Residual magnitudes below 1e-5 are reported as numerical zero. Raw extrema and closure error bound rounding. Independent solo_alpha and static_alpha never enter the split.',
    'The proxy is 480 instance 4 intersected with semantic 13..18 and valid, repeated onto the native optical mask. Proxy absence carries no ownership assignment. Core uses the supplied motion support flag.',
    'Z is optical depth in m. Coverage requires alpha >=0.5. Hit requires absolute Z error <=0.15+0.025 Zref. Stereo requires both views. Solo hit is an independent-render diagnostic only.',
    'Deletion is available for 069/079/084/094. At original beam coordinates, count covered samples at prior vehicle depth, nearer, farther, and low coverage separately. Neither uncovered nor farther samples establish recovered road or another identity.',
    'Deletion RGB compares corrected/full versus corrected/delete using the same frozen H15 mapping, uint8 values. No raw-vs-corrected comparison. Shadow changes are included. No post-delete owner split inferred.',
    'Sparse only. No full-body extrapolation. Mask proxy inclusion and per-view sample counts are reported. No GPU, model deserialization, optimizer or image writes.']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):
            h.update(data)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def verify(tag):
    assert re.fullmatch('[UV](10|15|20|25)',tag)
    job=J[tag[0]]
    root=job/'score'/tag
    step=int(tag[1:])*1000
    stage=job/'scale_z'/str(step)
    path=stage/'run'/f'complete_{step:06d}.pt'
    assert root.resolve()==root and stage.resolve()==stage
    manifest=sha(root/'manifest.json')
    if tag in KNOWN:
        assert manifest==KNOWN[tag]
    sys.path.insert(0,str(H/'scale_z/views'))
    import bindings
    assert Path(bindings.__file__)==H/'scale_z/views/bindings.py'
    m=bindings.verify(root,str(step),full=False)
    assert m['formal'] and m['step']==step and m['cameras']==list(bindings.CAM)
    assert m['views_sha']==PINS[VIEWS] and m['ray_index']==PINS[REFERENCE/'index.json']
    rec=read(stage/'receipt.json')
    assert rec['status']=='Z_TRAIN_COMPLETE' and rec['kind']=='formal' and rec['last']==step
    assert rec['evaluation']==manifest and rec['counters']['optimizer_updates']==step and not rec['counters']['smoke']
    assert rec['checkpoint']==m['checkpoint_path']==str(path)
    cert=read(path.with_suffix('.pt.json'))
    assert cert['sha256']==rec['sha256']==m['checkpoint'] and cert['step']==step
    assert cert['status']=='COMPLETE_STATE_SAVED' and cert['bytes']==path.stat().st_size
    source=BENCH/(tag+'.json')
    hist={}
    if source.is_file():
        b=read(source)
        assert b['status']=='PASS' and b['script']==PINS[BENCH/'benchmark.py']
        assert b['evidence']['manifest']==manifest and b['evidence']['checkpoint']==m['checkpoint']
        hist={u['raw']:u for u in b['geometry']['rows'] if u['actor']=='a3'}
        assert set(hist)==set(FRAMES[:-1])
    return root,m,hist,dict(root=str(root),checkpoint=m['checkpoint'],manifest=manifest,
       receipt=sha(stage/'receipt.json'),fit=m['fit'],benchmark=sha(source) if hist else None,
       checkpoint_verification='Signed-off stage, export and checkpoint sidecar digests plus byte count. No weight I/O.')

def optical(cam):
    c=read(CAL)[cam]
    assert c['source_size']==[1920,1280] and (c['W'],c['H'])==(480,320)
    k=np.asarray(c['K'])
    x,y=cv2.initUndistortRectifyMap(np.diag([4.,4.,1.])@k,np.asarray(c['source_distortion']),
                 None,np.diag([2.,2.,1.])@k,(960,640),cv2.CV_32FC1)
    return (x>=0)&(x<1919)&(y>=0)&(y<1279)

def mask(row,valid):
    assert not row['train']
    for k in ('instance','semantic','valid'):
        assert sha(row[k])==row['input_sha256'][k]
    labels=cv2.imread(row['instance'],-1)
    sem=np.load(row['semantic'],allow_pickle=False)
    low=cv2.imread(row['valid'],0)>0
    assert labels.shape==low.shape==sem.shape==(320,480) and np.array_equal(low,valid[::2,::2])
    body=(labels==4)&(sem>=13)&(sem<=18)&low
    return body.repeat(2,0).repeat(2,1)&valid

def weights(alpha,owner,static):
    alpha,owner,static=[np.asarray(v,dtype=np.float64) for v in (alpha,owner,static)]
    assert alpha.shape==owner.shape==static.shape
    assert all(np.isfinite(v).all() and v.min()>=-TOL and v.max()<=1+TOL for v in (alpha,owner,static))
    remainder=alpha-owner-static
    assert remainder.min()>=-TOL,'owner+static exceeds composite alpha'
    other=np.where(abs(remainder)<TOL,0.,remainder)
    env=1.-alpha
    w=np.stack([owner,static,other,env],axis=-1)
    assert np.max(abs(w.sum(-1)-1.))<=TOL
    return w,remainder

def depth_flags(alpha,z,ref):
    assert np.isfinite(alpha).all() and np.isfinite(z).all() and np.isfinite(ref).all() and (ref>0).all()
    assert alpha.shape==z.shape==ref.shape
    cov=alpha>=.5
    dz=z-ref
    tol=.15+.025*ref
    hit=cov&(abs(dz)<=tol)
    early=cov&(dz < -tol)
    late=cov&(dz>tol)
    assert np.array_equal(hit.astype(int)+early+late,cov.astype(int))
    return dict(covered=cov,hit=hit,near=early,far=late,weak=~cov)

def sample(root,m,row,index,j,views,opticals):
    raw=row['raw']
    key=row['name']+f'_{j}.npz'
    stem=f'{raw:03}_{CAM[j]}'
    ref=REFERENCE/key
    ray=root/'rays'/key
    assert sha(ref)==index['paths'][stem][key] and sha(ray)==m['rays'][key]
    with np.load(ref,allow_pickle=False) as q:
        assert int(q['tag'])==4 and len(q['beam'])==row['n'] and q['valid'].sum()==row['usable']
        uv=q['uv']
        xy=np.floor(uv[:,None]+np.array([.5,0.])[None,:,None]).astype(int)
        x,y=xy.transpose(2,0,1)
        assert ((xy>=0)&(xy<[960,640])).all()
        entry=dict(valid=q['valid'],core=q['core'],ref=q['z'],beam=q['beam'],x=x,y=y)
    view=views[raw,CAM[j]]
    assert abs(m['files'][stem+'.png']['model_timestamp']-view['model_timestamp'])<1.e-6
    body=mask(view,opticals[j])
    entry['proxy']=body[y,x]
    with np.load(ray,allow_pickle=False) as q:
        for name in ('alpha','owner','static','z','solo_alpha','solo_z'):
            arr=q[name]
            assert arr.shape==x.shape and np.isfinite(arr).all()
            entry[name]=arr.astype(np.float64)
    dropped=stem+'.npz'
    assert (dropped in m['depth'])==(raw in DELETE_FRAMES)
    if dropped in m['depth']:
        p=root/'depth'/dropped
        assert sha(p)==m['depth'][dropped]
        d=read(p.with_suffix('.json'))
        assert d['camera']==CAM[j] and d['stem']==stem and d['delete_a3_max']==0
        fp=root/'corrected'/(stem+'.png')
        assert sha(fp)==m['files'][fp.name]['corrected']
        pixels=cv2.imread(str(fp),cv2.IMREAD_COLOR)[:,:,::-1]
        with np.load(p,allow_pickle=False) as q:
            # Cross-check both ray conventions against the independently saved full maps.
            np.testing.assert_array_equal(q['alpha'][y,x],entry['alpha'])
            np.testing.assert_allclose(q['depth'][y,x],entry['z'],rtol=2e-6,atol=1.e-5)
            deleted=q['delete_rgb']
            assert pixels.shape==deleted.shape==(640,960,3) and deleted.dtype==np.uint8
            entry['del_alpha']=q['delete_alpha'][y,x].astype('d')
            entry['del_z']=q['delete_z'][y,x].astype('d')
            entry['diff']=np.abs(pixels[y,x].astype(np.int16)-deleted[y,x])
    support=dict(proxy_pixels=int(body.sum()),joint_valid_pixels=int(entry['valid'].sum()),
        distinct_valid_xy=len(np.unique(xy[entry['valid'],0],axis=0)),
        valid_inside_proxy=int(entry['proxy'][entry['valid'],0].sum()))
    return entry,support

def pair(left,right,which=0):
    assert set(left)==set(right)
    for name in ('valid','core','beam'):
        np.testing.assert_array_equal(left[name],right[name])
    n=len(left['beam'])
    cols={k:np.stack([side[k] if side[k].ndim==1 else side[k][:,which] for side in (left,right)],axis=1)
          for k in left}
    assert cols['ref'].shape==(n,2)
    cols['w'],cols['other_raw']=weights(cols['alpha'],cols['owner'],cols['static'])
    cols.update(depth_flags(cols['alpha'],cols['z'],cols['ref']))
    solo=depth_flags(cols['solo_alpha'],cols['solo_z'],cols['ref'])
    cols['solo_hit']=solo['hit']
    cols['solo_covered']=solo['covered']
    if 'del_alpha' in cols:
        drop=depth_flags(cols['del_alpha'],cols['del_z'],cols['ref'])
        cols.update({'del_'+k:v for k,v in drop.items()})
    return cols

def subset(d,sel):
    return {k:v[sel] for k,v in d.items()}

def pool(items):
    assert items
    keys=set.intersection(*(set(d) for d in items))
    return {k:np.concatenate([d[k] for d in items]) for k in sorted(keys)}

def deletion(d,j):
    if 'del_alpha' not in d:
        return None
    delta=d['diff'][:,j]
    ma=delta.mean(1)
    covered=d['del_covered'][:,j]
    before=d['hit'][:,j]
    after=d['del_hit'][:,j]
    z=d['del_z'][:,j]-d['ref'][:,j]
    return dict(n=len(z),covered=int(covered.sum()),low_coverage=int((~covered).sum()),
            at_original_depth=int(after.sum()),nearer=int(d['del_near'][:,j].sum()),farther=int(d['del_far'][:,j].sum()),
            from_prior_hit=int((before&after).sum()),median_delta_vs_ref_m=float(np.median(z[covered])) if covered.any() else None,
            mean_alpha=float(d['del_alpha'][:,j].mean()),corrected_rgb_mae_u8=float(ma.mean()),
            corrected_unchanged=int((delta.max(1)==0).sum()),corrected_max_delta_le_3=int((delta.max(1)<=3).sum()))

def summary(d,compact=False):
    n=len(d['w'])
    if not n:
        return None
    out=dict(beams=n,both_covered=int(d['covered'].all(1).sum()),both_hit=int(d['hit'].all(1).sum()),
             solo_both_hit=int(d['solo_hit'].all(1).sum()),both_owner_ge_half=int((d['owner']>=.5).all(1).sum()))
    for j,key in enumerate(('front','right')):
        weights_mean=d['w'][:,j].mean(0)
        mean=dict(zip(('a3','static','other_dynamic','environment'),weights_mean.tolist()))
        cam=dict(mean=mean,owner_ge_half=int((d['owner'][:,j]>=.5).sum()),static_ge_half=int((d['static'][:,j]>=.5).sum()))
        if not compact:
            c=d['covered'][:,j]
            dz=d['z'][:,j]-d['ref'][:,j]
            cam.update(covered=int(c.sum()),hit=int(d['hit'][:,j].sum()),near=int(d['near'][:,j].sum()),
                far=int(d['far'][:,j].sum()),low_coverage=int(d['weak'][:,j].sum()),
                signed_z_bias_m=float(dz[c].mean()) if c.any() else None,
                mean_absolute_z_error_m=float(abs(dz[c]).mean()) if c.any() else None,
                other_raw_range=[float(d['other_raw'][:,j].min()),float(d['other_raw'][:,j].max())],
                owner_q05_q50_q95=np.percentile(d['owner'][:,j],[5,50,95]).tolist(),
                deletion=deletion(d,j))
        out[key]=cam
    if not compact:
        out.update(proxy_both=int(d['proxy'].all(1).sum()),core_both=int(d['core'].all(1).sum()),
                after_delete_both_hit=int(d['del_hit'].all(1).sum()) if 'del_hit' in d else None,
                after_delete_both_covered=int(d['del_covered'].all(1).sum()) if 'del_hit' in d else None)
    return out

def table(tag,index,views,opticals):
    root,manifest,hist,proof=verify(tag)
    records={}
    eligible=[]
    with_delete=[]
    for row in [r for r in index['rows'] if r['actor']=='a3']:
        raw=row['raw']
        assert row['side']==3 and row['tag']==4 and row['pair']=='FR'
        left,s1=sample(root,manifest,row,index,1,views,opticals)
        right,s3=sample(root,manifest,row,index,3,views,opticals)
        whole=pair(left,right)
        valid=left['valid']
        primary=subset(whole,valid)
        alt=subset(pair(left,right,1),valid)
        sel=primary['proxy'].all(1)
        core=primary['core'].all(1)
        joint=primary['hit'].all(1)
        typical=summary(primary)
        if hist and row['usable']>=30:
            h=hist[raw]
            assert h['n']==typical['beams'] and h['good'][0]==typical['both_hit']
            assert h['covered'][0]==typical['both_covered'] and h['solo_good']==typical['solo_both_hit']
        if row['usable']>=30:
            eligible.append(primary)
        if raw in DELETE_FRAMES:
            with_delete.append(primary)
        records[f'{raw:03}']=dict(raw=raw,eligible=row['usable']>=30,reference=row['name'],
             projected_pairs=row['n'],support=dict(front=s1,right=s3),primary=typical,
             alternate_floor=summary(alt,True),proxy_intersection=summary(subset(primary,sel),raw!=79),
             core=summary(subset(primary,core),True),all_projected=summary(whole,True))
        if raw==79:
            records['079'].update(on_hit=summary(subset(primary,joint),True),
                 on_miss=summary(subset(primary,~joint),True),
                 solo_rescued=int((~joint&primary['solo_hit'].all(1)).sum()),
                 solo_lost=int((joint&~primary['solo_hit'].all(1)).sum()))
    assert [r['raw'] for r in records.values()]==list(FRAMES)
    combined=summary(pool(eligible))
    delete=summary(pool(with_delete))
    assert combined['beams']==1055 and records['079']['primary']['beams']==313 and delete['beams']==634
    assert sha(root/'manifest.json')==proof['manifest']
    return dict(evidence=proof,eligible=combined,deletion_subset=delete,frames=records)

def run(tags):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.nice(0)==19
    assert len(os.sched_getaffinity(0))==1 and cv2.getNumThreads()==1
    assert all(sha(p)==v for p,v in PINS.items()),'Pinned reference or renderer changed'
    track=read(D/'evidence/actor_roster.json')['4']
    assert read(ALIAS)['aliases']['a3']==track and 4 in read(D/'config_C.json')['dynamic_actor_ids']
    ref=read(REFERENCE/'index.json')
    assert ref['source']==PINS[R/'s1_registration_20261227/rays.py']
    views={(v['raw'],v['camera']):v for v in read(VIEWS)}
    opticals={j:optical(cam) for j,cam in CAM.items()}
    assert len(views)==597
    out=dict(schema=1,status='PASS',scope='sparse paired a3 LiDAR returns',owner=4,track=track,
        source=sha(__file__),inputs={str(k):v for k,v in PINS.items()},protocol=PROTOCOL,
        arm_results={tag:table(tag,ref,views,opticals) for tag in tags})
    assert 'torch' not in sys.modules
    return out

def encode(value):
    return (json.dumps(value,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()

def save(record):
    target=HERE/'attribution.json'
    assert not target.is_symlink()
    if target.exists():
        old=read(target)
        field='arm_results'
        assert all(record[k]==v for k,v in old.items() if k!=field),'Preserve prior receipt'
        for tag,item in old[field].items():
            assert record[field].setdefault(tag,item)==item,'Existing arm changed'
        if record==old:
            return target
    data=encode(record)
    with tempfile.NamedTemporaryFile(dir=HERE,delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name,target)
    assert target.read_bytes()==data
    return target

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('tags',nargs='*')
    a.add_argument('--write',action='store_true')
    args=a.parse_args()
    for p in (Path('/'),HERE,W):
        assert shutil.disk_usage(p).free>=10_000_000_000
    result=run(args.tags or ['U10','V10'])
    if args.write:
        p=save(result)
        print('PASS',p,sha(p),p.stat().st_size)
        for tag,r in result['arm_results'].items():
            print(tag,r['eligible']['both_hit'],r['frames']['079']['primary'])
    else:
        print(encode(result).decode().strip())
if __name__=='__main__':
    main()

