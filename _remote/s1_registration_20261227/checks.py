"""Secondary checks. Preserve original score. Independent width, optical and side-image interventions."""
from depth import *
import inspect
def wider(radius):
    scope=dict(vars(a))
    Y,X=np.mgrid[-radius:radius+1,-radius:radius+1]
    scope.update(R=radius,Y=Y,X=X,GRID=np.stack([X,Y],axis=2).astype('f'))
    for fun in [a.valid,a.patches,a.peak,a.shifts]:
        exec(inspect.getsource(fun),scope)
    return scope
def test(row):
    n=row['name'];i=row['raw'];k=row['side']
    cams=[views(i,m.CAM[j],True) for j in (1,k)]
    info=measure(row);ref=info['ref'][:,:,None]
    extra=dict(solo_alpha=info['solo_alpha'][:,:,0,:].mean(0).tolist(),solo_mae_unfiltered=np.abs(info['solo_z'][:,:,0,:]-ref).mean(0).tolist(),
               med=abs(info['z'][:,:,0,:]-ref).mean(1),replaced={})
    extra['quantiles']=np.percentile(extra.pop('med'),[25,50,75,90,95],axis=0).tolist()
    if row['actor'] not in ['a7','a17','a3','a11','a10']:return extra
    q=[np.load(O/'ref'/f'{n}_{j}.npz') for j in (1,k)]
    mask=q[0]['valid'];x,y=[t['canvas'][mask] for t in q]
    keys=['real','D15','H15','Omni']
    def patches(f,pts):
        out={}
        for l in keys:
            gray=a.gray(f[l]);out[l]=a.patches(gray,pts)
            if l in ('real','Omni'):
                for sigma in (1.5,3):
                    out[l+str(sigma)]=a.patches(cv2.GaussianBlur(gray,(0,0),sigma),pts)
        return out
    f=patches(cams[0],x);s=patches(cams[1],y)
    def assess(ft,st):
        r=detail(f[ft],s[st]);return [r['ok'],min(r['f']['margin'],r['r']['margin']),r['px']]
    def contrast(u):return float(np.sqrt(np.mean(((u[145]-u[143])**2+(u[161]-u[127])**2)/4)))
    extra['gradient']={l:[contrast(f[l]),contrast(s[l])] for l in keys}
    for ft,st in [('H15','Omni'),('Omni','H15'),('H15','real'),('real','H15')]:
        extra['replaced'][ft+'_'+st]=assess(ft,st)
    for l in ('real','Omni'):
        for sig in ['1.5','3']:
            extra['replaced'][l+'_blurSide'+sig]=assess(l,l+sig)
            extra['replaced'][l+'_blurFront'+sig]=assess(l+sig,l)
    if row['actor'] in ['a17','a10','a3']:
        sub=wider(16)
        keep=sub['valid'](x)&sub['valid'](y)
        extra['inner']=int(keep.sum())
        if keep.sum()>=30:
            for label,fn in [('8','shifts'),('16','shifts')]:
                method=a.shifts if label=='8' else sub['shifts']
                r=method({1:[cams[0][l] for l in keys],k:[cams[1][l] for l in keys]},k,np.c_[x,y],keep)
                extra[label]={l:dict(ok=e['ok'],px=e['px'],f=info0(e['forward']),r=info0(e['reverse'])) for l,e in zip(keys,r['estimates'])}
    return extra
def info0(x):
    return {k:x[k] for k in ('xy','edge','peak','margin','texture')}
def run():
    result={r['name']:test(r) for r in idx['rows'] if r['usable']>=30}
    save(B/'records/checks.json',dict(rows=result,source=sha(__file__),definition='Secondary tests. Blur sigma on pre-filtered float gray. Gradient RMS central difference on fixed rays. Alternative search tested on common 19 px inner support only.'))
    a7=[v for k,v in result.items() if k.endswith('_a7')]
    for k in a7[0]['replaced']:
        r=[v['replaced'][k] for v in a7];print(k,sum(g[0] for g in r),np.round(np.mean([g[1] for g in r]),5))
    for l in ['real','D15','H15','Omni']:print(l,np.mean([g['gradient'][l] for g in a7],0))
    for k,v in result.items():
        if '16' in v:print(k,v['inner'],[(q,v[q]['H15']['ok'],round(v[q]['H15']['px'],2)) for q in ('8','16')])
if __name__=='__main__':run()
