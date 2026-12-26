"""Recompose any angular model in native linear arrays, then run identical evaluation."""
from angular import *
# The experiment's control.py and the upstream metrics' control.py are unrelated.
from restrict import supported
assert Path(sys.modules["control"].__file__)==K/'control.py'
del sys.modules["control"]
sys.path.insert(0,str(K/'color'))
sys.path.insert(0,str(K/'seam'))
import seam as sm
import fit_color as base
def replay():
    fit=read(K/'records/restrict.json')
    assert fit['source']==sha(K/'restrict.py') and fit['training']==tr
    assert not set(sm.HELD)&set(tr)
    groups={}
    for n,d in fit['models'].items():
        p=D/(n+'.npz')
        assert sha(p)==d
        with np.load(p) as f:groups[n]=(f['grid'],f['heads'])
        (D/n).mkdir(exist_ok=True)
    rows=[]
    for i in sm.HELD:
        for c in cam:
            x,t=supported(i,c)
            for name,(grid,heads) in groups.items():
                y=apply(i,c,x,t,grid,heads)
                assert np.isfinite(y).all()
                dst=D/name/f'{i:03}_{c}.png'
                frame=np.rint(np.clip(y,0.,1.)*255).astype('B')
                if name=='env':assert np.array_equal(cv2.imread(str(dst))[:,:,::-1],frame)
                else:assert cv2.imwrite(str(dst),frame[:,:,::-1])
                rows.append(dict(raw=i,camera=c,model=name,sha=sha(dst),outside=float(((y<0)|(y>1)).mean())))
    save(D/'manifest_restrict.json',dict(views=rows,source=sha(Path(__file__)),fit=sha(K/'records/restrict.json')))
def score():
    ref=read(K/'seam/baseline.json')
    pinned=read(D/'manifest_restrict.json')
    assert pinned['fit']==sha(K/'records/restrict.json') and pinned['source']==sha(Path(__file__))
    lookup={(v['raw'],v['camera'],v['model']):v for v in pinned['views']}
    files,_=sm.holdout(sm.BASE,True)
    names=['road','sky_only','tied','supported']
    rows={};pairs=[];images=[];units=[];last={};temporal=[]
    for i in sm.HELD:
        data={k:sm.source(sm.V[i,k]) for k in sm.CAM}
        render=[{} for name in names]
        ims={}
        for k,c in sm.CAM.items():
            gt=base.real(i,c)
            x=base.bench.png(files[i,c])
            a=[x]
            for key in names[1:]:
                dst=D/key/f'{i:03}_{c}.png'
                assert sha(dst)==lookup[i,c,key]['sha']
                a.append(base.bench.png(dst))
            for j,q in enumerate(a):render[j][k]=sm.luma(q[:,:,::-1])
            raw=ims[k]=[base.canvas(z) for z in [gt]+a]
            psnr=[float(-10*np.log10(np.mean((z.astype(float)-raw[0])**2)/255**2)) for z in raw[1:]]
            mean_y=np.asarray([z.mean((0,1))@base.LUMA for z in raw])
            err=mean_y[1:]-mean_y[0]
            sky=(data[k]['seg']==10)&data[k]['valid']
            sky=sm.cv2.erode(sky.astype('B'),np.ones((3,3),'B'))>0
            mae=[float(abs(r[k]-data[k]['gt'])[sky].mean()) for r in render]
            clip=[float(np.mean((z==0)|(z==255))) for z in a]
            images.append(dict(raw=i,camera=c,psnr=psnr,sky_mae=mae,clip=clip))
            if k in last:temporal.append(dict(raw=i,camera=c,drift=abs(err-last[k]).tolist()))
            last[k]=err
        for side,pair,p in base.beams(i):
            x,y=p[:,:2],p[:,2:4]
            diff=np.stack([base.m.interp(a,x)-base.m.interp(b,y) for a,b in zip(ims[1],ims[side])],1)
            for owner in np.unique(p[:,4]):
                sel=p[:,4]==owner
                if sel.sum()<30:continue
                actor=base.m.aliases.get(int(owner),'static')
                z=diff[sel]
                units.append(dict(raw=i,pair=pair,actor=actor,n=int(sel.sum()),residual=abs(z[:,1:]-z[:,:1]).mean((0,2)).tolist()))
        for k,j,tag in [(3,1,'R_to_F'),(1,3,'F_to_R'),(2,1,'L_to_F'),(1,2,'F_to_L')]:
            for kind in ('sky','road'):
                d=sm.strips(i,k,j,data,kind,[q[k] for q in render])
                if d:rows.setdefault(tag+'_'+kind,[]).append(d)
        obj=sm.sky_pairs(i,data,render)
        if obj:pairs.append(obj)
    assert len(images)==117 and len(units)==127 and len(pairs)==39
    def paired(v,key,include_gt=False):
        x=np.asarray([r[key] for r in v]);j=int(include_gt)
        return dict(n=len(v),mean=x.mean(0).tolist(),supported_vs_tied_ci=base.m.interval(v,x[:,j+3]-x[:,j+2]),
                    supported_vs_road_ci=base.m.interval(v,x[:,j+3]-x[:,j]),supported_lt_tied=int((x[:,j+3]<x[:,j+2]).sum()))
    metrics={}
    for c in ('all',*cam):
        s=[v for v in images if c=='all' or v['camera']==c]
        metrics[c]={key:paired(s,key) for key in ('psnr','sky_mae','clip')}
        metrics[c]['drift']=paired([v for v in temporal if c=='all' or v['camera']==c],'drift')
        print(c,*[metrics[c][key]['mean'] for key in ('psnr','sky_mae','drift')])
    groups={}
    for pair in ('FR','LF'):
        for a in ('static','vehicle','a3'):
            v=[q for q in units if q['pair']==pair and ((a=='vehicle' and q['actor']!='static') or q['actor']==a)]
            if v:groups[a+'_'+pair]=paired(v,'residual')
    print('FR',groups['static_FR']['mean'],groups['vehicle_FR']['mean'])
    stats={}
    for tag,v in rows.items():
        q=sm.summary(v)
        stats[tag]={k:paired(v,k,True) for k in ('abs_effect','signed_effect','boundary','abs_boundary')}
        assert np.allclose(stats[tag]['signed_effect']['mean'][:2],ref['stats'][tag]['signed_effect'],atol=1e-6)
        print(tag,stats[tag]['signed_effect']['mean'],stats[tag]['abs_effect']['mean'])
    sky={key:paired(pairs,key,True) for key in ('mae','signed','residual')}
    print('sky',sky['mae']['mean'],sky['residual']['mean'])
    compact={tag:[{k:r[k] for k in ('raw','signed_effect','abs_effect','boundary')} for r in group] for tag,group in rows.items()}
    save(K/'records/restrict_eval.json',dict(methods=names,reference_in_seam_and_sky=True,quality=metrics,groups=groups,
        seam=stats,sky=sky,sources={str(p):sha(p) for p in [Path(__file__),D/'manifest_restrict.json',K/'records/restrict.json',K/'seam/seam.py']},
        rows=compact,images=images,units=units,pairs=pairs))
if __name__=='__main__':
    replay()
    score()
