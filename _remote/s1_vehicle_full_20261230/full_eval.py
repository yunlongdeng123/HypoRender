#!/root/autodl-tmp/envs/drivingeditor/bin/python -IB
"""Scene065 original physical RGB evaluation on one low-priority CPU core.

./full_eval.py --check --write
./full_eval.py --omni117 --write
./full_eval.py /root/autodl-tmp/_wsjob/s1_vehicle_full_20261230/Omni40 --write
./full_eval.py /path/to/score/U10 --write
./full_eval.py --compare <trial-label> <reference-label> --write

All outputs under evaluation/ are small JSON records. Default labels are directory
names with _597 or _117. --label sets an explicit label for a separate evaluation.
"""
from pathlib import Path
import argparse,hashlib,io,json,math,os,re,shutil,sys,tempfile
from collections import Counter
if not __debug__:
    raise RuntimeError('Assertions required')
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
if os.nice(0)<19:
    os.nice(19-os.nice(0))
os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
import numpy as np
import cv2
from PIL import Image
cv2.setNumThreads(1)

SRC=Path(__file__).resolve()
HERE=SRC.parent
OUT=HERE/'evaluation'
R=HERE.parent
W=Path('/root/autodl-tmp/_wsjob')
WORK=W/HERE.name
O=W/'scene065_consistency_20261221/omni'
G=W/'s1_registration_20261227/omni'
N=R/'s1_d_hires_20261227'
RGB=W/N.name/'rgb'
H=R/'s1_h35_20261227'
COORD=W/H.name/'coord'
VIEWS=COORD/'scene/views.json'
CAL=W/'s1_multiview_a9_20261204/data/calibration.json'
ARCH=R/'s1_vehicle_density_20261228/quality.json'
OMNI='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
CAM=dict(zip(CAMS,'FLR'))
ALL=[(i,c) for i in range(199) for c in CAMS]
TRAIN=[k for k in ALL if k[0]%5!=4]
HELD=[k for k in ALL if k[0]%5==4]
SPLITS={'all_597':ALL,'historical_480':TRAIN,'historical_117':HELD}
METRICS=('psnr','ssim_y','lpips')
PROTO=[
    'Physical rectified 960x640 PNGs, native rendering, no response calibration. SHA-256 checked exports and fixed physical GT on the same camera indices.',
    'Historical groups use raw modulo 5 equal to 4 for 117 and the remaining 480. They remain fixed when all 597 views are used in training. Only the historical 480-view models leave the 117 out.',
    'Image metrics give each physical image equal weight. RGB PSNR on valid pixels. SSIM-Y with an 11x11 Gaussian and complete valid support. LPIPS Alex v0.1 with invalid pixels set to 128.',
    'Vehicle proxy = projected identity and semantic 13..18 and optical validity on 480 grid, expanded 2x to native validity. Body PSNR, body SSIM-Y and LPIPS on 12 px context crop of at least 96x96. Crop PSNR and SSIM also provided.',
    'Main comparison: >=128 proxy pixels on 480 grid. First average each vehicle over its eligible observations, then average vehicles equally. Tiny proxy masks (1..127) are reported separately. Missing and undefined observations are never scored as zero.',
    'OmniRe was trained on 597 views and uses its native raw/198 object clock. Historical 480x320 renders are verified only for inventory, never resized or used as native scores.',
    'Matching exported pixels to a checked manifest verifies file identity. The rendering program supplies the physical camera declaration. The physical GT is independently checked against fixed source views.']
PINS={
 O/'plan.json':'9901c539af718c2e4e5177794f1cb412a8715d782ecb65abacc0418098d4ff66',
 O/'renders/complete.json':'7dc2b8bb7db2aff2a3e4ce455abfbe2ceb7814a321257c3b38d73a11c5f31017',
 G/'complete.json':'4e53f8878aae5f8788daa05a50dc9b7795d305979792434d2648350ee7ef7f89',
 VIEWS:'e5a2d1a900294e6e388faab5b7374a7aadd95b9e91706945a0c7e443617fb38b',
 COORD/'scene/offsets.json':'22795d2f0c5f51d1b9516dfb52637aad66d007d4f56df48971cc436da573d627',
 COORD/'D/runtime/config_C.json':'d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578',
 RGB/'manifest.json':'4f38d8ff46a098a46573d4a2b3bf3a991cb03bae562c3531863420c4fe8b096b',
 WORK/'rgb/manifest.json':'d7b49bbb32a82f2d39bafc9e9b8cd4581762d9b4937587cab442bbcd58716dc9',
 CAL:'5b35e188afe80a86fb306733217b10af2e82eee7d3c18df21e7f368f0b04197a',
 N/'native_eval.py':'5871d1dcce86d658ee7cd0021326a084c1f4d580eb9e136a80d0b0911b3e9cda',
 N/'hires_color.py':'e07839d0455b4fb25ad915c37ac6720238e721f11b8706971df82b79149f8b06',
 H/'init_eval/photo.py':'5ba48a5a9f4395cab94013d31e1aa0ffeca6bdcbeb7eac86fe31cd4fed2de7f1',
 H/'scale_z/views/capture.py':'8e2025823e2b6b05773c505004296cb21f9bb8585804f76c9d5ecb3e8a28ff04',
 ARCH:'308e94b05358d4b29607c1d8de90a6362717ecd686fc76ad2ce582a82550c972',
 ARCH.parent/'quality.py':'c254425ace1ee5e60e2f662c410608ce1831cfc20b2fc37f06dbeea5646ac231'}
def read(p):
    return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(4<<20),b''):
            h.update(part)
    return h.hexdigest()
def digest(data):
    return hashlib.sha256(data).hexdigest()
def text_digest(v):
    return digest(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
def label(v):
    assert re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,140}',v)
    return v
def save(name,obj):
    assert OUT.resolve()==OUT and shutil.disk_usage(HERE).free>10_000_000_000
    p=OUT/(label(name)+'.json')
    OUT.mkdir(exist_ok=True)
    data=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if p.exists():
        assert not p.is_symlink() and p.read_bytes()==data,('preserve existing record',p)
    else:
        with tempfile.NamedTemporaryFile(dir=OUT) as t:
            t.write(data)
            t.flush()
            os.fsync(t.fileno())
            os.link(t.name,p)
    assert p.read_bytes()==data
    print('SAVED',p,len(data),sha(p),file=sys.stderr,flush=True)

def filename(key):
    return f'{key[0]:03}_{key[1]}.png'

def image(p,pin,size=(960,640),pixels=None):
    data=p.read_bytes()
    assert digest(data)==pin,p
    with Image.open(io.BytesIO(data)) as im:
        assert (im.format,im.mode,im.size,im.n_frames)==('PNG','RGB',size,1),p
        arr=np.array(im)
    if pixels:
        assert digest(arr.tobytes())==pixels
    return arr

def optical(name):
    v=read(CAL)[name]
    k=np.array(v['K'])
    assert (v['W'],v['H'])==(480,320) and v['source_size']==[1920,1280]
    x,y=cv2.initUndistortRectifyMap(np.diag([4.,4.,1.])@k,np.array(v['source_distortion']),
          None,np.diag([2.,2.,1.])@k,(960,640),cv2.CV_32FC1)
    return (x>=0)&(x<1919)&(y>=0)&(y<1279)

def box(a,limit):
    lo,hi=int(a.min()),int(a.max())
    length=min(limit,max(96,hi-lo+1+24))
    start=min(limit-length,max(0,(lo+hi+1-length)//2))
    return start,start+length

def samples(row,valid,actors):
    for key in ('instance','semantic','valid'):
        assert sha(row[key])==row['input_sha256'][key]
    ids=cv2.imread(row['instance'],-1)
    sem=np.load(row['semantic'],allow_pickle=False)
    low=cv2.imread(row['valid'],0)>0
    assert np.array_equal(low,valid[::2,::2]) and ids.shape==sem.shape==low.shape
    selected=(sem>=13)&(sem<=18)&low
    for actor in actors:
        m=(ids==actor)&selected
        area=int(m.sum())
        if not area:
            continue
        mask=m.repeat(2,0).repeat(2,1)&valid
        y,x=np.where(mask)
        x0,x1=box(x,960)
        y0,y1=box(y,640)
        bounds=[x0,y0,x1,y1]
        assert int(mask.sum())>=area
        yield 'a'+str(actor-1),area,bounds,mask[y0:y1,x0:x1]

def scene():
    assert all(sha(p)==v for p,v in PINS.items()),'Pinned data or scorer changed'
    actors=read(COORD/'D/runtime/config_C.json')['dynamic_actor_ids']
    rows={(u['raw'],u['camera']):u for u in read(VIEWS)}
    plan=read(O/'plan.json')
    assert len(rows)==len(plan['rows'])==597 and len(actors)==16 and set(rows)==set(ALL)
    assert plan['checkpoint']==OMNI and plan['omni_split']==[597,0] and plan['s1_split']==[480,117]
    off=read(COORD/'scene/offsets.json')['dz_m']
    for index,(key,r) in enumerate(zip(ALL,plan['rows'])):
        assert key==(r['raw'],r['camera']) and index==r['image_index']
        assert r['s1_train']==(key[0]%5!=4)
        m=rows[key]
        assert r['K']==m['K'] and abs(r['timestamp_s']-m['timestamp_s'])<1e-8
        tr=np.array(r['T_source_world_from_camera'])
        tr[2,3]+=off[key[0]]
        np.testing.assert_allclose(tr,m['T_source_world_from_camera'],atol=1e-9,rtol=0)
    return dict(rows=rows,actors=actors,rgb=read(RGB/'manifest.json'),
                extra=read(WORK/'rgb/manifest.json'),valid={c:optical(c) for c in CAMS})

def gt_at(scene,key):
    i,c=key
    m=scene['rows'][key]
    name=('holdout' if i%5==4 else 'train')+'/physical/'+filename(key)[:-4]+'.u8'
    data=(RGB/name).read_bytes()
    assert digest(data)==scene['rgb'][name] and sha(m['image'])==m['input_sha256']['image']
    gt=np.frombuffer(data,dtype=np.uint8).reshape(640,960,3)
    assert np.array_equal(gt[::2,::2],cv2.imread(m['image'],1)[:,:,::-1]),name
    return gt

def legacy_diagnostic(scene,key,gt):
    i,c=key
    assert c=='CAM_FRONT'
    if i%5==4:
        name=f'legacy_front/{i:03}.u16'
        data=(WORK/'rgb'/name).read_bytes()
        assert digest(data)==scene['extra'][name]
    else:
        name=f'train/legacy_front/{i:03}.u16'
        data=(RGB/name).read_bytes()
        assert digest(data)==scene['rgb'][name]
    arr=np.frombuffer(data,dtype='<u2').reshape(640,960,3)/4.
    delta=np.abs(gt[scene['valid'][c]]-arr[scene['valid'][c]])
    assert delta.max()>0
    return float(delta.mean())

def inventory(scene):
    history=read(O/'renders/complete.json')
    old=read(G/'complete.json')
    assert history['checkpoint']==old['checkpoint']==OMNI and history['canvas']==[480,320]
    assert history['optimizer_updates']==old['model_updates']==0 and old['trained_on_all_597']
    assert history['plan']==PINS[O/'plan.json']
    for data,keys,size,folder in [(history,ALL,(480,320),O),(old,HELD,(960,640),G)]:
        assert [(v['raw'],v['camera']) for v in data['rows']]==keys
        assert len({v['rgb'] for v in data['rows']})==len(keys)
        for key,row in zip(keys,data['rows']):
            p=folder/'renders'/filename(key)
            assert row['path']==str(p)
            image(p,row['sha256'],size,row['rgb'])
    counts={k:Counter() for k in SPLITS}
    tiny={k:Counter() for k in SPLITS}
    seen={}
    legacy=[]
    historical={v['key']:v for v in read(ARCH)['rows']}
    for key in ALL:
        gt=gt_at(scene,key)
        if key[1]=='CAM_FRONT':
            legacy.append(legacy_diagnostic(scene,key,gt))
        group='historical_480' if key[0]%5!=4 else 'historical_117'
        for actor,n,xy,m in samples(scene['rows'][key],scene['valid'][key[1]],scene['actors']):
            rec=f'{actor}_{key[0]:03}_{CAM[key[1]]}'
            seen[rec]=[n,xy,int(m.sum())]
            for k in ('all_597',group):
                (counts if n>=128 else tiny)[k][actor]+=1
            if group=='historical_117' and n>=128:
                assert xy==historical[rec]['xyxy'] and int(m.sum())==historical[rec]['n']
    assert [sum(q.values()) for q in counts.values()]==[1935,1558,377]
    assert [sum(q.values()) for q in tiny.values()]==[323,252,71]
    return dict(status='INVENTORY_PASS',source=sha(SRC),inputs={str(k):v for k,v in PINS.items()},
                historical_omni_480x320=dict(verified=597,eligible_for_960=False),
                archived_omni_960x640=dict(verified=117,missing=480,missing_raw=[i for i in range(199) if i%5!=4]),
                training_views_omni=597,physical_gt=597,legacy_front_different=199,
                front_legacy_vs_physical_mae_u8=float(np.mean(legacy)),
                physical_gt_verified_at_even_pixels=597,old_view_table_train_true=sum(r['train'] for r in scene['rows'].values()),
                grouped_by='raw%5 with 4 in historical_117',vehicle_views=counts,small_vehicle_views=tiny,
                support_sha=text_digest(seen),protocol=PROTO)

def validate_rows(m,keys,scene):
    assert set(m['files'])=={filename(k) for k in keys},'Missing or extra image keys'
    assert m.get('legacy_front',False) is False and m.get('physical',True) is True
    assert m.get('corrected',False) is False and not m.get('calibrated',False)
    for index,key in enumerate(ALL):
        name=filename(key)
        if name not in m['files']:
            continue
        rec=m['files'][name]
        assert (rec['raw'],rec['camera'])==key and re.fullmatch('[a-f0-9]{64}',rec['native'])
        assert not rec.get('legacy_front',False) and rec.get('physical',True) is True
        row=scene['rows'][key]
        if 'model_timestamp' in rec:
            assert abs(rec['model_timestamp']-row['model_timestamp'])<1e-6
        if 'K' in rec:
            np.testing.assert_allclose(rec['K'],np.diag([2.,2.,1.])@row['K'],atol=1e-6,rtol=0)
        if 'image_index' in rec:
            assert rec['image_index']==index

def source(root,scene):
    if root is None:
        h=read(G/'complete.json')
        assert h['trained_on_all_597'] and h['model_updates']==0 and h['checkpoint']==OMNI
        assert len(h['rows'])==117
        files={}
        for v in h['rows']:
            name=filename((v['raw'],v['camera']))
            assert v['path']==str(G/'renders'/name)
            files[name]=dict(v,native=v['sha256'])
        validate_rows(dict(files=files),HELD,scene)
        return G/'renders',HELD,files,dict(name='Omni40_117',checkpoint=OMNI,step=40000,training_views=597,
            training_split='all_597',source_manifest=PINS[G/'complete.json'],root=str(G/'renders'),
            physical_camera_proof='Pinned native render plan and per-view K, pose, image index, file and pixel hashes.')
    root=root.absolute()
    assert root.resolve()==root and root.is_dir() and root.is_relative_to(W)
    fp=root/'manifest.json'
    m=read(fp)
    assert m['status']=='PASS' and m['resolution']==[960,640] and m['optimizer_updates']==0
    assert m['views'] in (117,597) and m['views']==len(m['files'])
    historical=m['views']==117
    if historical:
        assert m['source']==PINS[H/'scale_z/views/capture.py'] and m['formal']
        assert m['held']==list(range(4,199,5)) and m['cameras']==list(CAMS)
        keys=HELD
        count,split=480,'historical_480'
    else:
        keys=ALL
        count,split=m['training_views'],m['training_split']
        assert (count,split) in [(597,'all_597'),(480,'historical_480')]
    views_sha=m['views_sha']
    if views_sha!=PINS[VIEWS]:
        path=Path(m['views_path'])
        assert path.is_relative_to(W) and sha(path)==views_sha
        changes=read(path)
        assert len(changes)==597 and {(x['raw'],x['camera']) for x in changes}==set(ALL)
        for row in changes:
            ref=scene['rows'][row['raw'],row['camera']]
            for k in ('K','T_source_world_from_camera','model_timestamp','timestamp_s'):
                np.testing.assert_allclose(row[k],ref[k],rtol=0,atol=1.e-8)
    validate_rows(m,keys,scene)
    expected=set(m['files'])
    if historical:
        probe='delete_a9_119_CAM_FRONT_480.png'
        assert sha(root/probe)==m['delete_a9_render']
        expected.add(probe)
    assert {p.name for p in root.glob('*_CAM_FRONT*.png')}==expected
    ck=Path(m['checkpoint_path'])
    assert ck.is_relative_to(W) and '..' not in ck.parts and ck.is_file()
    assert sha(ck)==m['checkpoint'],'Checkpoint SHA mismatch'
    if m['checkpoint']==OMNI:
        assert count==597 and m['step']==40000
        assert m['source_manifest']==PINS[G/'complete.json'] and m['inputs'][str(O/'plan.json')]==PINS[O/'plan.json']
        assert m['clock']=='raw/198' and m['novel_view']
        assert m['cpu']==sha(HERE/'omni597_cpu.json') and m['script']==sha(HERE/'render_omni597.py')
    elif ck.with_suffix('.pt.json').exists():
        meta=read(ck.with_suffix('.pt.json'))
        assert meta['sha256']==m['checkpoint'] and meta['step']==m['step'] and meta['bytes']==ck.stat().st_size
    for key in keys:
        v=m['files'][filename(key)]
        if 'native_path' in v:
            assert Path(v['native_path'])==root/filename(key)
    declared=m.get('legacy_front') is False or all(v.get('legacy_front') is False for v in m['files'].values())
    evidence='Frozen native export' if historical else (
       'Physical declaration, no legacy camera, manifest and camera table' if declared else
       'Physical grid metadata and camera table. No separate per-view legacy declaration.')
    return root,keys,m['files'],dict(name=root.name+'_'+str(len(keys)),checkpoint=m['checkpoint'],
        step=m['step'],training_views=count,training_split=split,source_manifest=sha(fp),
        root=str(root),views_sha=views_sha,physical_camera_proof=evidence)

def valid_ssim(valid):
    return cv2.erode(valid.astype('B'),np.ones((11,11),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0

def metrics(gt,pred,valid,model,photo,body=None):
    assert gt.dtype==pred.dtype==np.uint8 and gt.shape==pred.shape and gt.shape[:2]==valid.shape
    support=valid_ssim(valid)
    assert support.any()
    y=[cv2.cvtColor(im.astype('f'),cv2.COLOR_RGB2GRAY) for im in (gt,pred)]
    ss=photo.n.ssim(*y)
    error=(gt.astype('f')-pred)**2
    def scores(roi):
        ok=roi&support
        assert roi.any()
        mse=float(error[roi].mean(dtype='d'))
        psnr=float(10*np.log10(255**2/max(mse,1.e-12)))
        ssim=float(ss[ok].mean(dtype='d')) if ok.any() else None
        return psnr,ssim,int(ok.sum())
    psnr,ssim,n=scores(valid if body is None else body)
    lp=float(photo.lp(model,[gt,pred],valid)[0])
    out=dict(psnr=psnr,ssim_y=ssim,lpips=lp,ssim_centers=n)
    if body is not None:
        out['crop_psnr'],out['crop_ssim_y'],_=scores(valid)
    return out

def avg(rows,keys=METRICS):
    d={'n':len(rows)}
    for k in keys:
        vals=[r[k] for r in rows if r.get(k) is not None]
        d[k]=float(np.mean(vals)) if vals else None
        if len(vals)!=len(rows):
            d[k+'_n']=len(vals)
    return d

def vehicle_group(rows,roster):
    keys=(*METRICS,'crop_psnr','crop_ssim_y')
    by={a:avg([r for r in rows if r['actor']==a],keys) for a in roster}
    usable=[u for u in by.values() if u['n']]
    return dict(views=avg(rows,keys),equal_actors=avg(usable,keys),by_actor=by,
                absent=[a for a,item in by.items() if not item['n']])

def group(views,crops,roster):
    result={}
    for k,split in SPLITS.items():
        keys=set(split)
        v=[t for t in views if (t['raw'],t['camera']) in keys]
        subset=[t for t in crops if (t['raw'],t['camera']) in keys]
        result[k]=dict(expected=len(keys),available=len(v),missing=len(keys)-len(v),
            whole=avg(v),per_camera={c:avg([q for q in v if q['camera']==c]) for c in CAMS},
            vehicle=vehicle_group([r for r in subset if r['pixels_480']>=128],roster),
            under128=vehicle_group([r for r in subset if r['pixels_480']<128],roster))
    return result

def score(scene,root,chosen=None):
    root,keys,files,proof=source(root,scene)
    name=label(chosen or proof['name'])
    sys.path.insert(0,str(H/'init_eval'))
    import photo
    assert Path(photo.__file__)==H/'init_eval/photo.py'
    assert photo.torch.get_num_threads()==photo.torch.get_num_interop_threads()==cv2.getNumThreads()==1
    assert not photo.torch.cuda.is_initialized()
    net=photo.vis.network()
    views=[]
    crops=[]
    pixels=set()
    support={}
    ref=read(ARCH)
    omref={v['key']:v for v in ref['rows']}
    for count,key in enumerate(keys,1):
        raw,c=key
        row=scene['rows'][key]
        item=files[filename(key)]
        pred=image(root/filename(key),item['native'],pixels=item.get('rgb'))
        pixels.add(digest(pred.tobytes()))
        gt=gt_at(scene,key)
        valid=scene['valid'][c]
        scores=metrics(gt,pred,valid,net,photo)
        views.append(dict(raw=raw,camera=c,**scores))
        for actor,n,xy,m in samples(row,valid,scene['actors']):
            x0,y0,x1,y1=xy
            s=np.s_[y0:y1,x0:x1]
            stats=metrics(gt[s],pred[s],valid[s],net,photo,m)
            case=f'{actor}_{raw:03}_{CAM[c]}'
            support[case]=[n,xy,int(m.sum())]
            if n>=128 and raw%5==4:
                base=omref[case]
                assert xy==base['xyxy'] and int(m.sum())==base['n']
                if proof['checkpoint']==OMNI and (keys==HELD or item.get('reused')):
                    for k,legacy in [('psnr','psnr'),('ssim_y','ssim'),('lpips','crop_lpips')]:
                        assert abs(stats[k]-base[legacy][3])<2e-5,(case,k)
            crops.append(dict(raw=raw,camera=c,actor=actor,pixels_480=n,pixels=int(m.sum()),xyxy=xy,**stats))
        if count%60==0 or count==len(keys):
            print(name,count,len(crops),file=sys.stderr,flush=True)
    assert len(pixels)==len(keys),'Duplicate native predictions'
    assert sha((G/'complete.json') if root==G/'renders' else root/'manifest.json')==proof['source_manifest']
    assert not photo.torch.cuda.is_initialized()
    roster=['a'+str(i-1) for i in scene['actors']]
    splits=group(views,crops,roster)
    assert splits['historical_117']['vehicle']['views']['n']==377
    if keys==ALL:
        assert splits['all_597']['vehicle']['views']['n']==1935 and len(crops)==2258
    if proof['checkpoint']==OMNI and (keys==HELD or all(files[filename(k)].get('reused') for k in HELD)):
        vals=splits['historical_117']
        assert abs(vals['whole']['psnr']-28.26235097659)<1.e-6
        assert abs(vals['whole']['lpips']-.164444807566)<2.e-5
        assert abs(vals['vehicle']['equal_actors']['lpips']-.135644445)<2.e-5
    return dict(status='PASS',schema=1,label=name,script=sha(SRC),protocol=PROTO,
        inputs={str(p):h for p,h in PINS.items()},evidence=proof,weights=photo.vis.WEIGHTS,
        available=len(keys),missing=597-len(keys),support_sha=text_digest(support),
        roster=roster,summary=splits,images=views,vehicles=crops)

def paired(trial,base):
    for k in ('schema','script','protocol','inputs','weights','roster'):
        assert trial[k]==base[k],k
    assert trial['protocol']==PROTO and trial['script']==sha(SRC)
    def index(entry):
        key=lambda v:(v['raw'],v['camera'])
        assert entry['status']=='PASS'
        vv={key(v):v for v in entry['images']}
        cc={(*key(v),v['actor']):v for v in entry['vehicles']}
        assert len(vv)==len(entry['images'])==entry['available'] and len(cc)==len(entry['vehicles'])
        assert set(vv) in (set(ALL),set(HELD))
        return vv,cc
    (v1,c1),(v2,c2)=map(index,(trial,base))
    rows=set(v1)&set(v2)
    actors={k for k in c1 if k[:2] in rows}
    assert actors=={k for k in c2 if k[:2] in rows}
    def gain(v,w):
        d=dict(v)
        for k in ('raw','camera','actor','pixels_480','pixels','xyxy','ssim_centers'):
            assert v.get(k)==w.get(k),k
        for k in (*METRICS,'crop_psnr','crop_ssim_y'):
            assert (v.get(k) is None)==(w.get(k) is None)
            if v.get(k) is not None:
                d[k]=(v[k]-w[k])*(-1 if k=='lpips' else 1)
        return d
    roster=trial['roster']
    def restrict(v,c):
        return group([v[k] for k in sorted(rows)],[c[k] for k in sorted(actors)],roster)
    diff=restrict({k:gain(v1[k],v2[k]) for k in rows},{k:gain(c1[k],c2[k]) for k in actors})
    return dict(status='PAIRED',script=sha(SRC),trial=trial['label'],reference=base['label'],
        metadata=[e['evidence'] for e in (trial,base)],available=len(rows),missing=597-len(rows),
        common_vehicle_observations=len(actors),same_training_split=trial['evidence']['training_split']==base['evidence']['training_split'],
        historical_117_seen_in_training=[e['evidence']['training_views']==597 for e in (trial,base)],
        sign='Positive favors trial. LPIPS = reference - trial. PSNR, SSIM = trial - reference.',
        protocol=PROTO,trial_summary=restrict(v1,c1),reference_summary=restrict(v2,c2),gain=diff)

def compare(labels):
    paths=[OUT/(label(k)+'.json') for k in labels]
    two=[read(p) for p in paths]
    assert [v['label'] for v in two]==list(labels)
    d=paired(*two)
    d['receipts']={str(p):sha(p) for p in paths}
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',nargs='?',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--omni117',action='store_true')
    p.add_argument('--compare',nargs=2,metavar=('TRIAL','REFERENCE'))
    p.add_argument('--write',action='store_true')
    p.add_argument('--label',type=label)
    a=p.parse_args()
    if sum(map(bool,(a.source,a.check,a.omni117,a.compare)))!=1:
        p.error('Provide exactly one source directory, --omni117, --check or --compare TRIAL REFERENCE.')
    for mount in (Path('/'),HERE,W):
        print('FREE',mount,shutil.disk_usage(mount).free,file=sys.stderr,flush=True)
    if a.check:
        obj=inventory(scene())
        name=a.label or 'inventory'
    elif a.compare:
        obj=compare(a.compare)
        name=a.label or '_vs_'.join(a.compare)
    else:
        obj=score(scene(),a.source,a.label)
        name=obj['label']
    if a.write:
        save(name,obj)
    brief={k:obj[k] for k in ('status','available','missing','support_sha','physical_gt',
        'front_legacy_vs_physical_mae_u8','same_training_split','historical_117_seen_in_training') if k in obj}
    for k,d in obj.get('summary',obj.get('gain',{})).items():
        brief[k]=dict(whole=d['whole'],equal_actors=d['vehicle']['equal_actors'])
    print(name,json.dumps(brief,allow_nan=False),flush=True)
if __name__=='__main__':
    main()

