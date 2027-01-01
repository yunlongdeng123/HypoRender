"""Paired pixel audit. Read-only native scores and geometry, no updates."""
import os,sys,json,shutil,io
from collections import Counter
from pathlib import Path
G=Path('/root/HypoRender/_remote/s1_geometry_20261231')
H=Path(__file__).resolve().parent
sys.path.insert(0,str(G))
import score_scan as sc
from score_scan import e,cv2,np,Image
sys.path.insert(0,str(G.parent/'s1_identity_20261230'))
import mask_build as mb
N=sc.ROOT
D=N/'review20/edges20'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert min(shutil.disk_usage(f).free for f in ('/',D))>10**10
cv2.setNumThreads(1)
ref=e.read(D.parent/'score/summary.json')
done=e.read(D.parent/'done.json')
assert ref['provenance']['contract']['receipts']['dense']==e.sha(N/'F20_contributions.json')
native=e.read(N/'F20_contributions.json')['rows']
cases=e.read(D.parent/'gray20/cases.json')
sources={}
for tag,root in [('G10',N/'F10'),('F20',N/'F20'),('Omni40',e.WORK/'Omni40')]:
    f=root/'manifest.json'
    assert e.sha(f)==ref['provenance']['contract']['manifests'][tag]
    sources[tag]=root,e.read(f)['files']
scene=sc.photo.check_inputs()
cover=e.read(N/'cover/manifest.json')
def packed(f):
    assert e.sha(N/'cover'/f)==cover['files'][f]
    with np.load(N/'cover'/f) as z:return dict(z)
def hist(a):return {str(k):int(v) for k,v in Counter(a.tolist()).items()}
def put(f,img):
    bio=io.BytesIO()
    Image.fromarray(img).save(bio,'WEBP',lossless=True,method=4)
    assert np.array_equal(np.array(Image.open(io.BytesIO(bio.getvalue()))),img)
    (D/f).write_bytes(bio.getvalue())
    return e.sha(D/f)
def up(x):return np.repeat(np.repeat(x,2,axis=0),2,axis=1)
def mae(a,b):return np.abs(a.astype(float)-b).mean(axis=2)
def mean(a):return round(float(np.mean(a,dtype='d')),6) if np.size(a) else None
def analyze(i,k,code):
    key=i,sc.CAMS[k];uid=f'{i:03}_{k}'
    f=D/f'edge_{uid}.npz'
    with np.load(f) as z:
        assert str(z['checkpoint'])==done['checkpoint'] and str(z['cpp'])==e.sha(H/'edge.cpp') and str(z['source'])==e.sha(H/'project_edges.py')
        L=z['layers'];x,y,w,h=map(int,z['rect'])
    cut=np.s_[y:y+h,x:x+w]
    pics=sc.cv.frame(scene,sources,key)
    grid,bg=sc.background(scene,key,pics)
    reg=grid[cut]
    im={q:a[cut] for q,a in pics.items()}
    gt=im['real'];rgb=im['F20']
    nativegray=native[uid]['outside']['gray']
    assert nativegray['n']==sum(bg['F20']['gray'])
    with np.load(N/f'masks/{uid}.npz') as z:
        lab=z['physical'];road=z['road_ok']
        assert np.array_equal(lab,z['train']) and np.array_equal(lab,np.asarray(Image.open(N/f'runtime/labels/{uid}.png')))
        why=up(z['reason_train'])[cut]
    sm=e.read(mb.DEST.parent/'side_masks/manifest.json')
    file=f'{i:03}_{key[1]}.npy'
    side=Path(sm['folder'])/file
    assert sm['masks'][file]==e.sha(side)
    assert np.array_equal(road,np.unpackbits(np.load(side)).reshape(320,480).astype(bool))
    _,sem,valid,_,old=mb.tl.read_masks(mb.V[key]);sem=up(sem)[cut]
    field=mb.readfields(i,k)
    z=packed('road_'+uid+'.npz')
    aux={q:np.unpackbits(z[q]).reshape(320,480).astype(bool) for q in ('nearby','reveal')}
    rays=packed(f'rays_{i:03}.npz')['hits']
    hits=np.zeros_like(lab,bool);hits.ravel()[rays['pix'][rays['cam']==k]]=True
    aux.update(road=road,rays=hits,unknown=lab==255,static=lab==0,exact=field['exact']>0,
        multiview=field['votes']>=2,win=field['win']==code)
    aux={name:up(a)[cut] for name,a in aux.items()}
    body=up(lab==code)[cut]
    dist=cv2.distanceTransform((lab!=code).astype('B'),cv2.DIST_L2,5)
    near=(reg==1)|(reg==3)
    adj=near&(up(dist)[cut]<=6)
    focus=(np.indices((h,w))[0]<120) if k==1 else np.ones((h,w),bool)
    gray={tag:near&sc.bg.error(pics['real'],pic)[2][cut] for tag,pic in pics.items() if tag!='real'}
    err=mae(rgb,gt)
    replay=(L[:,:,4:7]*255).clip(0,255)
    removed=(L[:,:,8:11]*255).clip(0,255)
    pre=mae(replay,rgb);post=mae(removed,gt)
    own=L[:,:,2]
    vis=1-L[:,:,7]
    high=vis>=.98
    pred=(own>=.5)&~body
    def metric(mask):
        n=int(mask.sum())
        if not n:return dict(n=0)
        m=L[mask];a=m[:,2]
        def wt(col):return round(float(m[:,col].sum(dtype='d')/a.sum(dtype='d')),6) if a.sum()>0 else None
        ok=mask&high
        return dict(n=n,target=mean(a),majority=int((a>=.5).sum()),other=mean(m[:,3]),static=mean(m[:,1]),env=mean(m[:,0]),
            center_out=wt(11),depth=wt(12),sigma_max=wt(13),sigma_min=wt(14),joint_m=mean(m[:,16])/max(1.e-7,1-mean(m[:,0])),offset_y=wt(17),
            avg_bg_coverage=mean(vis[mask]),high_bg=int(ok.sum()),low_bg=int((vis[mask]<.5).sum()),other_after=mean(m[:,19]),
            before=mean(err[ok]),after=mean(post[ok]),delta=mean((post-err)[ok]),change=mean(mae(rgb,removed)[ok]),
            better=int(((post<err)&ok).sum()),mae_native=mean(pre[mask]),native_p95=round(float(np.percentile(pre[mask],95)),4),
            sem=hist(sem[mask]),reason=hist(why[mask]),support={z:int(t[mask].sum()) for z,t in aux.items()})
    flag=gray['F20']
    masks=dict(original=flag,upper=flag&adj&focus,near=adj&focus,spill=pred&adj&focus,
        static_eligible=adj&focus&~aux['unknown'],unknown=adj&focus&aux['unknown'],
        core=cv2.erode(body.astype('B'),np.ones((9,9),'B'),borderType=0,borderValue=0).astype(bool))
    row=dict(i=i,cam=k,actor=code-1,rect=[x,y,w,h],frame_gray=nativegray,source=e.sha(f),
        result={name:metric(m) for name,m in masks.items()},counts={n:int(m.sum()) for n,m in gray.items()})
    # Contiguous vertical overshoot above a labelled surface. No wheel or underbody edges.
    span=range(32,96) if k==1 else range(64,192)
    overshoot=[];clipped=0
    for j in span:
        cols=np.flatnonzero(body[:,j])
        if len(cols)<8 or cols[0]<=0:continue
        y0=int(cols[0])
        stop=np.flatnonzero(own[:y0,j][::-1]<.5)
        length=int(stop[0]) if len(stop) else y0
        overshoot.append(length)
        clipped+=int(length==y0)
    row['top']=dict(n=len(overshoot),clipped=clipped,span=[span.start,span.stop],median=round(float(np.median(overshoot)),2) if overshoot else None,
        p90=round(float(np.quantile(overshoot,.9)),2) if overshoot else None)
    # A hit is a measured ray on the 480 grid. Count it once, never four times.
    # Average its complete 2x2 footprint rather than snapping to a favorable subpixel.
    records=[];seen=set()
    for beam in rays[rays['cam']==k]:
        t=int(beam['pix']);xx=2*(t%480)-x;yy=2*(t//480)-y
        if t in seen or not(0<=xx<w-1 and 0<=yy<h-1):continue
        sel=np.s_[yy:yy+2,xx:xx+2]
        if not masks['near'][sel].all():continue
        seen.add(t)
        f=L[sel];a=mean(f[:,:,2]);b=mean(1-f[:,:,7])
        records.append(dict(x=xx+x,y=yy+y,beam=int(beam['beam']),measured=float(beam['depth']),
            repeated=int(beam['other'])>=0,ground=bool(beam['ground']),weight=a,coverage=b,
            joint_m=mean(f[:,:,16])/max(1.e-7,1-mean(f[:,:,0])),target_m=mean(f[:,:,12])/a if a>.01 else None,
            removed_m=mean(f[:,:,18])/b if b>.01 else None,gray_subpixels=int(flag[sel].sum())))
    row['lidar']=records
    for kk in ['near','upper']:
        match=masks[kk]&high
        row['result'][kk]['paired_rgb']={label:mean(mae(im[label],gt)[match]) for label in ['G10','F20','Omni40']}
    if i in (172,58):
        z=cases['cases'][k]
        assert i==z['raw'] and z['xywh']==row['rect']
        for t,m in gray.items():assert np.flatnonzero(m).tolist()==z['points'][t]
        # Presentation panels only. No parameter arrays or raw attribution fields leave the server.
        def border(b):
            return b&~(cv2.erode(b.astype('B'),np.ones((3,3),'B'),borderType=cv2.BORDER_REPLICATE)>0)
        cyan=[77,250,229];pink=[255,79,143]
        true=gt.copy();true[border(body)]=cyan
        overlay=rgb.copy();overlay[border(body)]=cyan;overlay[border(own>=.5)]=pink
        layer=np.rint((1-own[:,:,None])*np.array([17,28,47])+own[:,:,None]*np.array(pink)).clip(0,255).astype('B')
        layer[border(body)]=cyan
        loc=gt.copy()
        loc[masks['upper']]=pink
        sup=np.full_like(gt,[36,57,76]);sup[aux['unknown']]=[126,113,83];sup[body]=cyan
        sup[aux['road']|aux['reveal']]=[119,164,255]
        gone=np.rint(removed).astype('B')
        gone[vis<.90]=[27,35,50]
        close=gt.copy()
        close[adj&focus]=[255,183,87];close[adj&focus&high]=[79,197,242]
        output=np.concatenate([gt,rgb,im['Omni40'],true,overlay,layer,loc,sup,gone,close],axis=1)
        name=f'case_{i}.webp'
        row['file']=name;row['hash']=put(name,output)
    print(uid,'gray target/core/near',[(t['n'],t.get('target'),t.get('mae_native')) for t in (row['result'][q] for q in ['original','core','near'])],flush=True)
    return row
rows=[analyze(i,k,a) for k,a,frames in [(1,2,range(167,174)),(2,18,range(55,62))] for i in frames]
d=dict(rows=rows,step=20000,checkpoint=done['checkpoint'],cases=e.sha(D.parent/'gray20/cases.json'),code={f:e.sha(H/f) for f in ['project_edges.py','edge.cpp','measure.py']})
(D/'measure.json').write_text(json.dumps(d,allow_nan=False,separators=(',',':'),sort_keys=True)+'\n')
