"""Separate historical five-view/15-image comparison and 39-time/117-image reference."""
from angular import *
sys.path.insert(0,str(K/'seam'))
import seam as sm
from PIL import Image
from skimage.metrics import structural_similarity
O=W/'scene065_consistency_20261221/omni'
X=K.parent/'s1_side_audit_20261225'
hist=read(X/'records/five.json')
plan=read(O/'plan.json')
assert sha(O/'plan.json')=='9901c539af718c2e4e5177794f1cb412a8715d782ecb65abacc0418098d4ff66'
assert plan['s1_split']==[480,117] and plan['omni_split']==[597,0] and plan['source_views']==sha(V)
orig=read(O/'all/inputs.json')
assert orig['plan']==sha(O/'plan.json')
canv={(r['raw'],r['camera']):r['images']['omni'] for r in orig['rows']}
def pixels(p):return np.asarray(Image.open(p).convert('RGB'))
def canvas(x):return np.asarray(Image.fromarray(x).resize((832,555),Image.Resampling.BILINEAR).crop((0,38,832,518)))
def run():
    five=[4,39,119,134,194]
    folder=H/'omni40';folder.mkdir(exist_ok=True)
    refpaths={(r['raw'],hist['source']['cameras'][r['view']]):r for r in hist['rows']}
    src,_=sm.holdout(sm.BASE,True)
    methods=['real','road','supported','omni40','omni5']
    paths=[];rows=[];st={};pairs=[]
    pins={(r['raw'],r['camera']):r['sha'] for r in read(D/'manifest_restrict.json')['views'] if r['model']=='supported'}
    for i in sm.HELD:
        gt={k:sm.source(sm.V[i,k]) for k in sm.CAM}
        pred=[{} for _ in range(3+int(i in five))]
        for k,c in sm.CAM.items():
            name=f'{i:03}_{c}.png';p=O/'renders'/name
            r=read(p.with_suffix('.json'));can=canv[i,c]
            assert r['sha256']==sha(p) and r['raw']==i and r['camera']==c and r['path']==str(p)
            assert can['sha256']==sha(can['path']) and np.array_equal(canvas(pixels(p)),pixels(can['path']))
            paths.append(r)
            dest=folder/name
            if not dest.exists():dest.symlink_to(p)
            assert dest.is_symlink() and dest.resolve()==p
            a=D/'supported'/name;assert sha(a)==pins[i,c]
            vs=[pixels(v[i,c]['image']),pixels(src[i,c]),pixels(a),pixels(p)]
            if i in five:
                row=refpaths[i,c];f=W/X.name/'omni5'/f"{i:03}_{row['view']}.png"
                vs.append(pixels(f))
                for m,x in [('gt',vs[0]),('omni',vs[-1])]:
                    assert hashlib.sha256(x.tobytes()).hexdigest()==row['sha256'][m]
                xy=[canvas(w).astype('d') for w in vs]
                psnr=[float(-10*np.log10(np.mean((b-xy[0])**2)/255**2)) for b in xy[1:]]
                ssim=[structural_similarity(xy[0],b,data_range=255,channel_axis=-1,gaussian_weights=True,use_sample_covariance=False) for b in xy[1:]]
                for label,values in [('psnr',psnr),('ssim',ssim)]:assert abs(row['omni'][label]-values[-1])<1.e-7
                rows.append(dict(raw=i,camera=c,psnr=psnr,ssim=ssim))
            for dest,x in zip(pred,vs[1:]):dest[k]=sm.luma(x[:,:,::-1])
        for k,j,tag in [(3,1,'R_to_F'),(1,3,'F_to_R'),(2,1,'L_to_F'),(1,2,'F_to_L')]:
            for kind in ('sky','road'):
                d=sm.strips(i,k,j,gt,kind,[y[k] for y in pred])
                if d:st.setdefault(tag+'_'+kind,[]).append(d)
        pairs.append(sm.sky_pairs(i,gt,pred))
    assert len(paths)==117 and len(rows)==15
    def summary(ids,n):
        def stat(pool,items):
            q=[x for x in pool if x['raw'] in ids]
            return dict(n=len(q),**{k:np.mean([x[k][:n] for x in q],0).tolist() for k in items})
        return dict(methods=methods[:n],seam={k:stat(p,['signed_effect','abs_effect']) for k,p in st.items()},sky=stat(pairs,['mae','residual']))
    all5=summary(five,5);all39=summary(sm.HELD,4)
    all5['visual']={}
    for c in ['all',*cam]:
        subset=[v for v in rows if c=='all' or v['camera']==c]
        all5['visual'][c]={k:np.mean([t[k] for t in subset],axis=0).tolist() for k in ('psnr','ssim')}
    out=dict(definition='visual excludes real, rendering methods in stated order. S1 held-out vs OmniRe fitting only.',
        source=sha(Path(__file__)),archive=sha(X/'records/five.json'),plan=sha(O/'plan.json'),original_inputs=sha(O/'all/inputs.json'),files=paths,
        five=all5,common=all39,rows=rows)
    save(K/'records/omni.json',out)
    print(all5['visual'],flush=True)
    for u in [all5,all39]:
        print(u['seam']['R_to_F_sky'],u['seam']['F_to_R_sky'],u['sky'],flush=True)
if __name__=='__main__':run()

