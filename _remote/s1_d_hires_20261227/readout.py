"""Compare paired 960 outputs on the fixed motion-compensated canvas and probe the readout mismatch."""
from fixed import *
import numpy as np,cv2,io
from PIL import Image
os.environ['CUDA_VISIBLE_DEVICES']=''
cv2.setNumThreads(1)
sys.path.insert(0,str(BASE))
import score as sc
from score import m
from native_eval import paired
sm=mod('strips480',A.parent/'s1_median_seam_20261226/seam/seam.py')
assert sha(sm.__file__)=='1887b8ca16bdeba1a958838a095f4a65655429aa4358313715818410c8598b6e'
assert sha(sc.__file__)=='62d08b7e31d288d4517311c95093e2ab6e2edfa84089b6b6eb88ed1424951c80'
def canvas(im):
    return np.array(Image.fromarray(im[:,:,::-1]).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))[:,:,::-1].copy()
def pool(im):return cv2.resize(im,(480,320),interpolation=cv2.INTER_AREA)
def psnr(a,b,v):
    return float(-10*np.log10(np.square((a[v].astype(float)-b[v])/255).mean()))
def run():
    files=read(G/'rgb/manifest.json')
    assert sha(G/'rgb/manifest.json')==read(A/'records/rgb_check.json')['manifest_sha256']
    units=[];photo=[];seams={}
    motion=read(m.Z/'motion/index.json')['rows']
    meta=read(A/'records/hires_color.json')
    proof={(row['raw'],row['camera']):row['hashes'] for row in meta['views']}
    old=iter(read(SCALE/'15k/score_color/rows.json'))
    for i in sm.HELD:
        ims={};lo={};down={};data={}
        for j,c in sm.CAM.items():
            state=sm.source(sm.V[i,j])
            data[j]=state
            valid=state['valid']
            key=f'{i:03}_{c}.png'
            fn=f'holdout/physical/{i:03}_{c}.u8'
            src=G/'rgb'/fn
            assert sha(src)==files[fn]
            real960=np.fromfile(src,dtype='B').reshape(640,960,3)[:,:,::-1].copy()
            gt=sm.image(sm.V[i,j],'image')
            assert np.array_equal(real960[::2,::2],gt)
            high=[]
            for k in ['D15','H15']:
                path=G/'hires'/k/'corrected'/key
                assert sha(path)==proof[i,c][k]
                high.append(cv2.imread(str(path),1))
            ims[j]=[canvas(x) for x in [real960,*high]]
            direct=[cv2.imread(str(z/'15k/appearance/pred'/key),1) for z in [SCALE,G]]
            lo[j]=[sm.luma(x) for x in direct]
            small=[pool(x) for x in high]
            down[j]=[sm.luma(x) for x in small]
            photo.append(dict(raw=i,camera=c,direct=[psnr(x,gt,valid) for x in direct],
                pooled=[psnr(x,gt,valid) for x in small],even=[psnr(x[::2,::2],gt,valid) for x in high],
                matched_pool=[psnr(x,pool(real960),valid) for x in small]))
        for j,k,tag in [(3,1,'R_to_F'),(1,3,'F_to_R'),(1,2,'F_to_L'),(2,1,'L_to_F')]:
            for region in ('sky','road'):
                q=sm.strips(i,j,k,data,region,lo[j]+down[j])
                if q is not None:
                    s=q['abs_effect']
                    seams.setdefault(tag+'_'+region,[]).append(dict(raw=i,direct=s[1:3],pooled=s[3:5]))
        with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03}.npz',motion[i]['sha256']))) as pack:
            for side,pair in m.SIDES.items():
                p=pack[pair]
                if not len(p):continue
                x,y=p[:,:2],p[:,2:4]
                both=list(zip(ims[1],ims[side]))
                mae=np.stack([abs(m.sample(a,x)-m.sample(b,y)).mean(1) for a,b in both],1)
                diff=np.stack([m.interp(a,x)-m.interp(b,y) for a,b in both],1)
                for owner in np.unique(p[:,4]):
                    sel=p[:,4]==owner
                    if sel.sum()<30:continue
                    actor=m.aliases.get(int(owner),'static')
                    prev=next(old)
                    assert (i,pair,actor,int(sel.sum()))==tuple(prev[k] for k in ('raw','pair','actor','n'))
                    px=None
                    if actor!='static':
                        z=m.shifts(ims,side,p,sel)
                        if 'estimates' in z:px=[a['px'] if a['ok'] else None for a in z['estimates']]
                    units.append(dict(raw=i,pair=pair,n=int(sel.sum()),actor=actor,px=px,
                        mae=mae[sel].mean(0,dtype='d').tolist(),
                        residual=abs(diff[sel]-diff[sel,:1]).mean((0,2)).tolist()))
    assert next(old,None) is None
    by={}
    for a in units:
        name='static' if a['actor']=='static' else 'vehicle'
        for key in {name,a['actor'],name+'_'+a['pair']}|({'without_a19'} if name=='vehicle' and a['actor']!='a19' else set()):
            by.setdefault(key,[]).append(a)
    def group(rows):
        t=[r for r in rows if r['px'] is not None];good=[a for a in t if None not in a['px']]
        p=np.array([a['px'] for a in good])
        return dict(n=len(rows),mae=np.mean([a['mae'] for a in rows],0).tolist(),residual=paired([dict(r,residual=r['residual'][1:]) for r in rows],'residual'),
            eligible=len(t),success=[sum(r['px'][k] is not None for r in t) for k in range(3)],common=len(good),
            shift=p.mean(0).tolist() if good else None,p95=np.percentile(p,95,axis=0).tolist() if good else None)
    groups={k:group(v) for k,v in sorted(by.items())}
    assert groups['vehicle']['eligible']==48
    outputs={c:{k:paired([r for r in photo if c=='all' or r['camera']==c],k) for k in ('direct','pooled','even','matched_pool')} for c in ['all',*CAMS]}
    strips={k:{v:paired(row,v) for v in ['direct','pooled']} for k,row in seams.items()}
    for j,w in enumerate([SCALE,G]):
        old=read(w/'15k/appearance/metrics.json')
        for k in strips:assert np.isclose(strips[k]['direct']['mean'][j],old['seam'][k]['abs_effect']['mean'][2])
    save(A/'records/readout.json',dict(source=sha(__file__),labels=['D15','H15'],groups=groups,units=units,seam=strips,
        resolution=outputs,views=photo,frames=seams,checkpoints=meta['checkpoints'],
        protocol='RGB calibrated. Motion compensation and bidirectional shifts on 832x480 from each actual 960, including real. Seam and readout PSNR on 480. Even uses original target locations. Pooled averages 2x2. Matched pool averages the reference too.'))
    print(outputs['all'],groups['vehicle'],groups['static'],strips['R_to_F_sky'])
if __name__=='__main__':run()
