"""Scene 065 paired background diagnostics. python -IB background_review.py [--verify]."""
import os,sys,hashlib,json,math,io,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from score_photo import e,cv2,np,N,OUT,MASK,MASKS,resources,check_inputs
assert __debug__ and len(os.sched_getaffinity(0))==cv2.getNumThreads()==1
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not cv2.ocl.useOpenCL()
RESULT=HERE/'background_review.json'
OLD=e.WORK
ROOTS=[OLD/'F10',N/'F10']
TAGS=['F10','I10']
PINS=['06210d34492234571755807292022960b39119c35e1b576fefba2b38e5da0c43',
      '9896bf27574b0095276844e19211ed834055389513d9f1452c6abf6cb1b94a3d']
PANEL=OUT/'panels/manifest.json'
assert e.sha(PANEL)=='7faaf5a45d7588850158b9ecd6e4552f4e8fd2a9cc3c40fc65b354a6c73d8979'
ROAD=OLD/'side_masks/manifest.json'
assert e.sha(ROAD)=='7a4e211d10d6fde523df596111a6d89c8564acd72c603d7ba5a1e51e54d182fb'
ROAD_SRC=e.read(ROAD)
FRONT='f904d975b29d712dae5158895e14a37e1c3d472142e0e76707a3f7bb416ed255'
assert e.sha(OLD/'runtime/views.json')=='fef3cfb891a87eec810ff3d27cbd3fba69712766c57e0db80342e15eb30965a9'
OLD_VIEWS={(v['raw'],v['camera']):v for v in e.read(OLD/'runtime/views.json')}
# Physical class, near flag, prior static route, current route, semantic background.
SHAPE=(3,2,2,5,2)
NB=int(np.prod(SHAPE))
P,NEAR,PREV,CUR,SEM=np.indices(SHAPE).reshape(5,-1)
BG=P!=2
CLEAR=P==0
UNKNOWN=P==1
KNOWN=SEM==1
PRIOR=PREV==1
DIRECT=CUR<3
LOST=PRIOR&(CUR==3)
# PER-PX fields: number, RGB SSE / SAE, flat gray error, near-128 error, new flat error.
PROTOCOL=[
 '597 shared 960 x 640 physical RGB views at 10K. Both exports, native pixels, masks and fixed GT are hash checked. No deletion render is scored.',
 'Physical 480 labels enlarged by nearest neighbor and intersected with native optical validity. Static = 0. Unknown = 255. Outside means all non-actor pixels including unknown. It is not assumed to be static.',
 'Near means within 6 low-resolution pixels of any physical vehicle identity. Distance uses OpenCV L2 mask 5. Roads and buildings proxy uses source semantic IDs 0..9, independently of whether physical ownership is resolved. Sky excluded from this proxy.',
 'For the front camera, map the 2x nearest-enlarged native training grids to the physical image with Brown distortion, nearest sampling. Side views already share physical coordinates. Static RGB eligibility uses train==0 or the additional side road-only route. Front reason 6 has RGB eligibility but no initialization eligibility.',
 'Lost means previously eligible for static RGB, now train==255 without road override. This is a label-level eligibility analysis. It does not recover actual gradient magnitudes or prove causality.',
 'Pooled errors in 8-bit RGB. Gray-error proxy requires mean absolute RGB error >=20, channel range <=10, luma in [64,192] and 7x7 population luma SD <=3. Strict middle-gray error requires each channel within 4 of 128 and mean absolute RGB error >=20. Both are image proxies, not estimates of missing geometry.',
 'Gray percentages divide by all pixels of the indicated stratum. New gray requires the I10 gray-error proxy and its absence in F10. Delta is I10 minus F10. Masked crop statistics exclude all physical vehicle IDs.'
]
def up(a):
    return cv2.resize(a.astype('u1',copy=False),(960,640),interpolation=cv2.INTER_NEAREST)
def read_checked(p,h):
    b=Path(p).read_bytes()
    assert e.digest(b)==h,p
    return b
def decode(b):
    return cv2.imdecode(np.frombuffer(b,dtype='u1'),cv2.IMREAD_UNCHANGED)
def load_model(j,scene):
    m=json.loads(read_checked(ROOTS[j]/'manifest.json',PINS[j]))
    assert m['status']=='PASS' and m['step']==10000 and m['views']==m['training_views']==597
    assert m['resolution']==[960,640] and m['optimizer_updates']==0
    assert e.sha(m['views_path'])==m['views_sha']
    for row in e.read(m['views_path']):
        ref=scene['rows'][row['raw'],row['camera']]
        for k in ('K','T_source_world_from_camera','model_timestamp','timestamp_s'):
            assert np.allclose(row[k],ref[k],rtol=0,atol=1e-8)
    e.validate_rows(m,e.ALL,scene)
    return m
def render(root,m,key):
    f=e.filename(key)
    meta=m['files'][f]
    b=read_checked(root/f,meta['native'])
    rgb=cv2.cvtColor(decode(b),cv2.COLOR_BGR2RGB)
    assert rgb.shape==(640,960,3) and rgb.dtype==np.uint8 and e.digest(rgb.tobytes())==meta['rgb']
    return rgb
def warp():
    cal=e.read(e.CAL)[e.CAMS[0]]
    K=np.diag([2.,2.,1.])@cal['K']
    return cv2.initUndistortRectifyMap(K,np.asarray(cal['source_distortion']),None,K,(960,640),cv2.CV_32FC1)
def codes(scene,key,grids,h):
    i,c=key;k=e.CAMS.index(c)
    valid=scene['valid'][c]
    row=scene['index'][key]
    m=MASK/row['file']
    with np.load(io.BytesIO(read_checked(m,row['sha256'])),allow_pickle=False) as z:
        phy=z['physical'];tr=z['train'];stat=z['static_ok'];road=z['road_ok'];reason=z['reason_train']
    assert np.isin(phy,[0,255]+scene['actors']).all() and not (stat&(tr!=0)).any() and not (road&(tr!=255)).any()
    # 0 ordinary static, 1 RGB-only restoration, 2 side road, 3 unknown, 4 vehicle.
    route=np.where(tr==0,np.where(stat,0,1),np.where(tr==255,np.where(road,2,3),4)).astype('u1')
    assert np.array_equal(route==1,reason==6)
    original=OLD_VIEWS[key]
    def get(name):return read_checked(original[name],original['input_sha256'][name])
    sem=np.load(io.BytesIO(get('semantic')),allow_pickle=False)
    low=decode(get('valid'))>0
    assert np.array_equal(low,valid[::2,::2])
    if not k:
        base=OLD/'runtime/inputs'
        fn=f'0065{i:03}.png'
        raw=(base/'mask/mask_0/Annotations'/fn).read_bytes()
        dyn=(base/'dynamic_masks/dynamic_mask_0'/fn).read_bytes()
        h.update(hashlib.sha256(raw).digest()+hashlib.sha256(dyn).digest())
        old=decode(raw)[::4,::4]
        assert old.shape==phy.shape
        def rect(a,fill):
            return cv2.remap(up(a),*grids,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=fill)
        previous=rect(old==0,0)
        current=rect(route,3)
    else:
        assert np.array_equal(phy,tr)
        fn=f'{i:03}_{c}.npy'
        side=read_checked(Path(ROAD_SRC['folder'])/fn,ROAD_SRC['masks'][fn])
        road_old=np.unpackbits(np.load(io.BytesIO(side),allow_pickle=False)).reshape(320,480)>0
        assert not (road&~road_old).any()
        old=decode(get('instance'))
        previous=up((low&(old==0)&(sem<=10))|road_old)
        current=up(route)
    car=(phy>0)&(phy<255)
    dist=cv2.distanceTransform((~car).astype('u1'),cv2.DIST_L2,5)
    cls=np.where(car,2,np.where(phy==255,1,0))
    index=up(cls*2+(dist<=6))
    index=((index*2+previous)*5+current)*2+up(low&(sem<=9))
    index[~valid]=NB
    return index
def error(gt,im):
    diff=cv2.absdiff(im,gt).astype('f')
    r,g,b=cv2.split(diff)
    sae=r+g+b
    sse=r*r+g*g+b*b
    y=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    variance=cv2.blur(y*y,(7,7))-cv2.blur(y,(7,7))**2
    r,g,b=cv2.split(im)
    high=np.maximum(np.maximum(r,g),b)
    low=np.minimum(np.minimum(r,g),b)
    flat=(high-low<=10)&(y>=64)&(y<=192)&(variance<=9)&(sae>=60)
    middle=(high<=132)&(low>=124)&(sae>=60)
    return sse,sae,flat,middle
def aggregate(index,fields):
    ids=index.ravel()
    def bincount(a=None):
        return np.bincount(ids,weights=None if a is None else a.ravel(),minlength=NB+1)[:NB]
    return np.column_stack([bincount()]+[bincount(a) for a in fields])
def describe(vec):
    n=int(vec[0])
    if not n:return dict(n=0)
    out=dict(n=n,new_gray=int(vec[9]),new_gray_pct=round(vec[9]*100/n,4))
    for a,name in zip((1,5),TAGS):
        sse,sae,flat,middle=vec[a:a+4]
        out[name]=dict(psnr=round(10*math.log10(255**2/max(sse/(3*n),1.e-12)),4),
            mae=round(sae/(3*n),4),gray=int(flat),gray_pct=round(flat*100/n,4),
            mid128_error=int(middle),mid128_error_pct=round(middle*100/n,4))
    out['delta_psnr']=round(out['I10']['psnr']-out['F10']['psnr'],4)
    return out
def strata(tab,full):
    def sumof(mask):return tab[mask].sum(0)
    def group(mask):return describe(sumof(mask))
    result=dict(valid=describe(tab.sum(0)),vehicles=group(~BG),outside=group(BG),
        static=group(CLEAR),unknown=group(UNKNOWN),semantic_bg=group(BG&KNOWN),
        previously_static_now_unknown=group(BG&LOST),static_both=group(BG&PRIOR&DIRECT),
        withheld_both=group(BG&~PRIOR&(CUR==3)),rgb_only=group(BG&(CUR==1)))
    for name,area in [('near',NEAR==1),('far',NEAR==0)]:
        for label,mask in [('outside',BG),('static',CLEAR),('unknown',UNKNOWN),('lost',BG&LOST)]:
            result[name+'_'+label]=group(mask&area)
    if full:
        for label,mask in [('outside',BG),('static',CLEAR),('unknown',UNKNOWN),('semantic_bg',BG&KNOWN)]:
            for code,route in enumerate(('ordinary','restored','road','withheld','other_id')):
                result[label+'_train_'+route]=group(mask&(CUR==code))
        for label,mask in [('lost',BG&LOST),('kept',BG&PRIOR&DIRECT)]:
            result['semantic_bg_'+label]=group(KNOWN&mask)
    gray=tab[BG,9].sum()
    change=tab[:,5]-tab[:,1]
    excess=change[BG].sum()
    result['attribution']={}
    for tag,mask in [('unknown',UNKNOWN),('static',CLEAR),('lost',BG&LOST),('kept',BG&PRIOR&DIRECT),
                     ('near',BG&(NEAR==1)),('semantic_bg',BG&KNOWN),('far_lost',BG&LOST&(NEAR==0))]:
        result['attribution'][tag]=dict(
            new_gray_pct_of_outside=round(100*tab[mask,9].sum()/gray,3) if gray else None,
            net_sse_pct_of_outside=round(100*change[mask].sum()/excess,3) if excess else None)
    return result
def main():
    assert sys.argv[1:] in ([],['--verify'])
    start=time.monotonic()
    scene=check_inputs()
    manifests=[load_model(j,scene) for j in range(2)]
    panels={(r['raw'],r['camera']):r for r in e.read(PANEL)['rows'] if r['file'] in ('a7.webp','a12.webp')}
    assert len(panels)==2
    table=np.zeros((3,NB,10))
    grids=warp()
    h=hashlib.sha256()
    examples={};worst=[]
    for pos,key in enumerate(e.ALL,1):
        i,c=key
        gt=e.gt_at(scene,key)
        index=codes(scene,key,grids,h)
        ims=[render(root,m,key) for root,m in zip(ROOTS,manifests)]
        f,v=[error(gt,x) for x in ims]
        fields=[*f,*v,v[2]&~f[2]]
        tab=aggregate(index,fields)
        assert int(tab[:,0].sum())==int(scene['valid'][c].sum())
        table[e.CAMS.index(c)]+=tab
        summary=describe(tab[BG].sum(0))
        assert summary['n']>0
        worst.append(dict(raw=i,camera=c,**summary))
        if key in panels:
            row=panels[key]
            for tag,man in zip(TAGS,manifests):assert man['files'][e.filename(key)]['native']==row['hashes'][tag]
            assert row['hashes']['mask']==scene['index'][key]['sha256']
            x,y,u,l=row['xyxy']
            crop=np.s_[y:l,x:u]
            val=aggregate(index[crop],[r[crop] for r in fields])
            examples[row['actor']]=dict(raw=i,camera=c,xyxy=row['xyxy'],stats=strata(val,False))
        if pos%100==0 or pos==1:print(pos,key,resources(),round(time.monotonic()-start,2),flush=True)
    assert h.hexdigest()==FRONT and len(examples)==2
    assert e.sha(MASK/'manifest.json')==MASKS and [e.sha(r/'manifest.json') for r in ROOTS]==PINS
    overall=strata(table.sum(0),True)
    assert overall['static']['n']+overall['unknown']['n']==overall['outside']['n']
    doc=dict(status='PASS',views=len(e.ALL),protocol=PROTOCOL,source=e.sha(__file__),
        metrics=e.sha(e.SRC),mask_manifest=MASKS,panels=e.sha(PANEL),render_manifests=dict(zip(TAGS,PINS)),front=FRONT,
        prior_road=e.sha(ROAD),native_valid_pixels=overall['valid']['n'],summary=overall,examples=examples,
        by_camera={c:strata(tab,False) for c,tab in zip(e.CAMS,table)},
        most_new_gray=sorted(worst,key=lambda v:-v['new_gray'])[:8],
        largest_psnr_drops=sorted(worst,key=lambda v:v['delta_psnr'])[:8])
    data=(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if '--verify' in sys.argv:assert RESULT.read_bytes()==data
    else:
        assert not RESULT.is_symlink()
        RESULT.write_bytes(data)
    print('VERIFIED',len(data),e.digest(data),resources(),round(time.monotonic()-start,2))
    for s in ('outside','static','unknown','previously_static_now_unknown','static_both'):
        print(s,overall[s])
    print('attribution',overall['attribution'])
if __name__=='__main__':main()

