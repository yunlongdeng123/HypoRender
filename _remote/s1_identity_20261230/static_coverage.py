"""CPU coverage of the 10K static gradients and preselected contact sheets."""
import sys,os,io,json,hashlib,shutil
from collections import Counter,defaultdict
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[var]='1'
if not __debug__:raise RuntimeError('Assertions required')
if os.nice(0)<19:os.nice(19-os.nice(0))
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import score_photo as sp
e=sp.e;np=sp.np;cv=sp.cv2
old=e.WORK;new=sp.N
sha,read=e.sha,e.read
out=HERE/'static_coverage.json'
panels=new/'score/panels/manifest.json'
count=lambda m:int(np.count_nonzero(m))
def stats(p):
    records=Counter();roads=defaultdict(set)
    for sub in ('R','5000','10000'):
        with (p/'fit1'/sub/'steps.jsonl').open() as log:
            for line in log:
                d=json.loads(line);m=d['stats'];i,cam=d['raw'],d['camera_name']
                assert d['observation_id']==f'{i:03}/{cam}'
                records[i,cam]+=1
                if cam!=e.CAMS[0]:roads[i,cam].add(m['road_added_pixels'])
    assert len(records)==597 and sum(records.values())==10000 and min(records.values())==16 and max(records.values())==17
    return records,roads
def road(doc,i,cam):
    p=Path(doc['folder'])/f'{i:03}_{cam}.npy'
    assert sha(p)==doc['masks'][p.name]
    return np.unpackbits(np.load(p,allow_pickle=False)).reshape(320,480)>0
def mask_frame(scene,key,roads,cache):
    i,c=key;k=e.CAMS.index(c);m=scene['index'][key]
    p=sp.MASK/m['file']
    assert sha(p)==m['sha256']
    with np.load(p,allow_pickle=False) as z:b,ok,rr,phys=[z[x] for x in ['train','static_ok','road_ok','physical']]
    v=scene['rows'][key]
    optical=scene['valid'][c][::2,::2]
    if k:
        for field in ('instance','semantic','valid','depth'):assert sha(v[field])==v['input_sha256'][field]
        inst=cv.imread(v['instance'],-1);sem=np.load(v['semantic'],allow_pickle=False)
        assert np.array_equal(cv.imread(v['valid'],0)>0,optical)
        tracked=np.isin(inst,scene['actors'])&(sem>=13)&(sem<=18)
        a=np.where(optical&(tracked|((inst==0)&(sem<=10))),inst,255).astype('B')
        with np.load(v['depth'],allow_pickle=False) as d:depth=d['depth']>0
        ra,rb=[road(d,i,c) for d in roads]
        assert np.array_equal(rr,rb) and np.array_equal(phys,b)
        assert np.array_equal(cv.imread(str(new/'runtime/labels'/m['file'].replace('.npz','.png')),-1),b)
        assert not (ra&(a!=255)).any() and not (rb&(b!=255)).any() and not (rb&~ra).any()
    else:
        # The front is trained on its native camera, not the rectified chart.
        optical=np.ones((320,480),bool)
        with np.load(old/f'runtime/cache/camera_{i:03}.npz',allow_pickle=False) as d:
            a=d['labels'].reshape(320,480);depth=d['depth'].reshape(320,480)>0
        with np.load(new/f'runtime/cache/camera_{i:03}.npz',allow_pickle=False) as d:
            assert np.array_equal(d['labels'].reshape(320,480),b)
            assert np.array_equal(d['depth'].reshape(320,480)>0,depth)
        for root,lab in [(old,a),(new,b)]:
            file=root/f'runtime/inputs/mask/mask_0/Annotations/0065{i:03}.png'
            im=cv.imread(str(file),-1)
            assert np.array_equal(im[::4,::4],lab)
            cache.update(hashlib.sha256(file.read_bytes()).digest())
        ra=rb=np.zeros_like(a,bool)
    assert not (ok&(b!=0)).any() and not ((a!=255)&~optical).any() and not ((b!=255)&~optical).any()
    return (a,ra,a==0),(b,rb,ok),optical,depth,phys
def tally(state,valid,depth,n):
    lab,road,geom=state
    base=lab==0
    static=base|road
    active=valid&(lab>0)&(lab<255)
    no=valid&(lab==255)
    r=dict(total=valid.size,inside=count(valid),outside=count(~valid),ignore_total=count(lab==255),
           ignore_inside=count(no),ignored_without_road=count(no&~road),dynamic=count(active),
           static_ok=count(geom),positive_depth_static_ok=count(geom&depth),static_rgb=count(base),
           rgb_only=count(base&~geom),road_extra=count(road),static_rgb_with_road=count(static))
    assert r['inside']==r['dynamic']+r['static_rgb_with_road']+r['ignored_without_road']
    r.update(draws=n,draw_inside=n*r['inside'],draw_static_rgb_with_road=n*r['static_rgb_with_road'])
    return r
def gray(im,gt):
    # A neutral patch with a clear colour discrepancy, not all gray road or metal.
    seed=(np.ptp(im,axis=2)<=3)&(im[:,:,1]>=112)&(im[:,:,1]<=144)&(np.abs(im.astype('i2')-gt).sum(2)>=60)
    _,ids,st,_=cv.connectedComponentsWithStats(seed.astype('B'),connectivity=8)
    large=st[:,4]>=16;large[0]=False
    return large[ids]
def maps():
    cal=read(e.CAL)[e.CAMS[0]];K=np.diag([2.,2.,1.])@np.array(cal['K'])
    mx,my=cv.initUndistortRectifyMap(K,np.array(cal['source_distortion']),None,K,(960,640),cv.CV_32FC1)
    return np.floor((my+.5)/2).astype('i'),np.floor((mx+.5)/2).astype('i')
def inspect(case,scene,front,a,b,ids):
    i,c=case['raw'],case['camera'];key=(i,c);u,v,r,t=case['xyxy'];sl=np.s_[v:t,u:r]
    valid=scene['valid'][c][sl]
    y,x=np.mgrid[v:t,u:r]//2
    view=ids[y,x]
    y,x=(z[sl] for z in front) if c==e.CAMS[0] else (y,x)
    inside=(x>=0)&(x<480)&(y>=0)&(y<320)&valid
    x=x.clip(0,479);y=y.clip(0,319)
    def static(m):return (m[0]==0)[y,x]|m[1][y,x]
    prev,now=static(a),static(b)
    off=inside&((view==255)|(view==0))
    lost=off&prev&~now;held=off&prev&now;absent=off&~prev&~now;gain=off&~prev&now
    tag=case['actor']
    gt=e.gt_at(scene,key)[sl]
    paths={'F10':old/'F10'/e.filename(key),'I10':new/'F10'/e.filename(key)}
    if case['kind']=='deletion':paths['I10_deleted']=new/'delete_10k'/f'{tag}.png'
    regions=dict(outside=~valid,unmapped=valid&~inside,inside=inside,target=inside&(view==int(tag[1:])+1),
            other_vehicle=inside&np.isin(view,scene['actors'])&(view!=int(tag[1:])+1),off_vehicle=off,
            lost=lost,kept=held,absent=absent,gained=gain,depth_lost=off&a[2][y,x]&~b[2][y,x],
            ignore_inside=off&(view==255),strict_background=off&(view==0),road_lost=off&a[1][y,x]&~b[1][y,x])
    def measure(mask):return {k:count(mask&m) for k,m in regions.items()}
    pred={k:gray(e.image(p,case['hashes'][k])[sl],gt) for k,p in paths.items()}
    item=dict(raw=i,camera=c,area=measure(np.ones_like(valid)),**{k:measure(m) for k,m in pred.items()})
    item['new_gray']=measure(pred['I10']&~pred['F10'])
    if 'I10_deleted' in pred:item['after_deletion_only']=measure(pred['I10_deleted']&~pred['I10'])
    return item
def run():
    print('start',sp.resources(),flush=True)
    scene=sp.check_inputs()
    cases=read(panels)['rows'];assert len(cases)==19
    case_index=defaultdict(list)
    for row in cases:case_index[row['raw'],row['camera']].append(row)
    logs=[stats(p) for p in [old,new]]
    roads=[read(p/'side_masks/manifest.json') for p in [old,new]]
    cams={k:{name:Counter() for name in ['F10','I10','changes']} for k in e.CAMS}
    cache=hashlib.sha256()
    front=maps()
    results={};aggregate=defaultdict(Counter)
    for j,key in enumerate(e.ALL):
        i,c=key
        a,b,valid,depth,physical=mask_frame(scene,key,roads,cache)
        for model,state,(draw,check) in zip(['F10','I10'],[a,b],logs):
            if c!=e.CAMS[0]:assert {count(state[1])}==check[key]
            cams[c][model].update(tally(state,valid,depth,draw[key]))
        f=(a[0]==0)|a[1];g=(b[0]==0)|b[1]
        cams[c]['changes'].update(rgb_lost=count(f&~g),rgb_gained=count(g&~f),
              rgb_to_ignore=count(f&~g&(b[0]==255)),rgb_to_dynamic=count(f&~g&(b[0]!=255)),
              static_ok_lost=count(a[2]&~b[2]),road_lost=count(a[1]&~b[1]))
        for row in case_index[key]:
            result=inspect(row,scene,front,a,b,physical)
            results[row['file']]=result
            if row['kind']=='deletion':
                for k,t in result.items():
                    if isinstance(t,dict):aggregate[k].update(t)
        if j%199==0:print('progress',j,sp.resources(),flush=True)
    assert len(results)==19
    for cam in cams.values():
        for n in ('F10','I10'):
            m=cam[n]
            m['static_rgb_fraction']=round(m['static_rgb_with_road']/m['inside'],6)
            m['draw_weighted_fraction']=round(m['draw_static_rgb_with_road']/m['draw_inside'],6)
    evidence=dict(script=sha(Path(__file__)),panels=sha(panels),mask=sha(sp.MASK/'manifest.json'),
        static_code=sha(new/'runtime/base_code/ablation_models.py'),dual=sha(HERE.parent/'s1_d_hires_20261227/dual.py'),
        static_masks=[sha(p/'side_masks/manifest.json') for p in [old,new]],front=cache.hexdigest())
    doc=dict(schema='hyporender.static-coverage.v1',bindings=evidence,scene='065',views=597,draws_per_model=10000,
        method=['480x320 loss support before confidence weighting. F10 static_ok is the label==0 eligibility equivalent, with no separate static depth veto. I10 static_ok comes from the verified geometry gate.',
        'Static RGB follows label==0 with positive confidence, plus disjoint side road L1. Depth eligibility does not imply a measured depth. Native front uses the full image; side validity is optical.',
        'Compare original 960x640 renders in fixed panel crops against the camera image. Map front to native training pixels via Brown distortion and nearest 2x expansion. Outside optical support and unmapped pixels are separate.',
        'Gray proxy: channels span <=3, green 112..144, RGB mean absolute error >=20 against the original image, 8-connected area >=16. Counts are diagnostic, not opacity.',
        'off_vehicle excludes every active physical owner; unknown foreground may remain. Aggregate sums 16 planned crops, excludes the 3 extra cases. I10_deleted is a distinct pass.'],
        coverage=cams,main16=aggregate,panels=results)
    for k in ['a7.webp','a12.webp']:print(k,results[k])
    print(cams);print(dict(aggregate))
    if sys.argv[1:]==['--write']:
        blob=(json.dumps(doc,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
        if not out.exists():
            with out.open('xb') as stream:stream.write(blob)
        assert out.read_bytes()==blob
        print('RECEIPT',out,sha(out),sp.resources())
    elif sys.argv[1:]==['--verify']:assert read(out)==doc
    else:raise SystemExit('use --write or --verify')
if __name__=='__main__':run()
