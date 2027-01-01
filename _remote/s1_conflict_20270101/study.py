"""Train-only selection, paired controls, no changes to the reconstruction checkpoint."""
from model import *
from concurrent.futures import ProcessPoolExecutor
ARMS=['fixed','move','copy','random','directed']
STEPS=96
FRACTION=.15
O=.60
SIGMA=(1.-O**2/3.)**.5
SEED=70102

def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
def choose(fit,data):
    pos,sig,x=data
    evidence={}
    total=np.zeros((len(x),2),'d');normal=np.zeros((len(x),2,3),'d')
    for d in fit:
        a=pos.detach().requires_grad_(True)
        p=d['cameras']['proj'](a,sig);q=p.detach().numpy()
        _,_,votes=derivatives(q,x,d['terms'],d['stop'],True)
        g=np.exp(2*x[:,1])
        area=2*np.pi*np.sqrt((q[:,3]*g+.3)*(q[:,5]*g+.3)-(q[:,4]*g)**2)
        mass=votes[:,:,0]/area[:,None]
        t=d['key'][0]
        evidence[t]=np.maximum(evidence.get(t,0.),mass)
        total+=mass
        for j in (0,1):
            grad=torch.tensor(votes[:,j,1:3]/area[:,None],dtype=torch.float32)
            h,=torch.autograd.grad(p[:,:2],a,grad,retain_graph=j==0)
            normal[:,j]+=h.numpy()
    seen=(np.stack(list(evidence.values()))>.001).sum(0)
    direction=normalize(normal[:,0]/total[:,0:1].clip(1e-10)-normal[:,1]/total[:,1:].clip(1e-10))
    # Positive and contradictory exterior footprints must both recur at different raw times.
    eligible=(seen.min(1)>=2)&(np.linalg.norm(direction,axis=1)>.99)
    priority=2*np.prod(total,axis=1)/total.sum(1).clip(1e-10)
    chosen=np.flatnonzero(eligible)
    chosen=chosen[np.argsort(-priority[chosen],kind='stable')][:int(len(x)*FRACTION)]
    return chosen,direction,eligible,seen

def start(arm,data,chosen,direction,rng):
    pos,sig,x=data; x=x.copy()
    anchor=pos.clone()
    if arm not in ('copy','random','directed'):
        return (pos.clone(),sig,x),anchor
    split=arm!='copy'
    ids=np.r_[np.arange(len(x)),chosen]
    anchor=pos[ids];p=anchor.clone()
    n=len(x);sd=sig[ids].clone()
    if split:
        axis=direction[chosen] if arm=='directed' else normalize(rng.normal(size=(len(chosen),3)))
        offset=O*sig[chosen].numpy()*np.exp(x[chosen,1])
        # Bound the offset against measured centres, equally for both orientation controls.
        u=torch.from_numpy((axis*offset.clip(max=.12)[:,None]).astype('f'))
        p[chosen]+=u;p[n:]-=u
        sd[chosen]*=SIGMA;sd[n:]*=SIGMA
    a=1./(1.+np.exp(-x[chosen,0]))
    # Match combined peak opacity for coincident siblings. Keep it identical in all extra-point arms.
    a=-np.expm1(.5*np.log1p(-a))
    x[chosen,0]=np.log(a/(1.-a))
    x=x[ids].copy()
    np.testing.assert_allclose(((p[chosen]+p[n:])/2).numpy(),pos[chosen].numpy(),rtol=0,atol=1e-6)
    return (p,sd,x),anchor

def fit_arm(arm,init,anchor,fit,order):
    pos,sig,x=init
    x=x.copy();origin=anchor.numpy()
    shift=pos.numpy().astype('d')-origin
    first=np.zeros((len(x),5),'d');second=first.copy()
    lr=np.array([.045,.018,.004,.004,.004])
    trace=[]
    for it,j in enumerate(order,1):
        d=fit[j]
        points=torch.tensor((origin+shift).astype('f'),requires_grad=arm!='fixed')
        q=d['cameras']['proj'](points,sig)
        val,grads,_=derivatives(q.detach().numpy(),x,d['terms'],d['stop'])
        g,h,r=grads[:,:,:2].transpose(1,0,2)
        der=g+np.where(h*r<0,np.sign(h)*np.maximum(0.,abs(h)-3*abs(r)),h)
        der[:,1]+=.002*x[:,1]/len(x)
        if arm!='fixed':
            grad=torch.tensor(grads[:,:2,2:].sum(1),dtype=torch.float32)
            dp,=torch.autograd.grad(q,points,grad)
            ds=dp.numpy()+.02*shift/len(x)
        else:ds=np.zeros_like(shift)
        D=np.concatenate([der,ds],axis=1)
        assert np.isfinite(D).all()
        first=.9*first+.1*D;second=.99*second+.01*D*D
        update=lr*first/(1-.9**it)/(np.sqrt(second/(1-.99**it))+1.e-9)
        x-=update[:,:2];x[:,0]=x[:,0].clip(-8.,5.);x[:,1]=x[:,1].clip(-1.6,1.6)
        shift-=update[:,2:]
        shift*=np.minimum(1.,.20/np.linalg.norm(shift,axis=1,keepdims=True).clip(1.e-10))
        if it in (1,24,48,len(order)):trace.append([it,val,float(np.linalg.norm(shift,axis=1).mean())])
    return (torch.tensor((origin+shift).astype('f')),sig,x),trace

def at_cases(name,data,ds):
    if name not in ('a1','a17'):return None
    results=[]
    for d in ds:
        i,k=d['key']
        f=Y/'coordinates'/f'{name}_{i:03}_{k}.npz'
        if not f.exists():continue
        with np.load(f) as u:
            y,x=u['y'],u['x']
        q=d['cameras']['proj'](data[0],data[1]).numpy()
        a=ref.run(q,data[2],d['depth'])[0][y,x]
        results.append(dict(i=i,k=k,n=len(a),mean=float(np.mean(a)) if len(a) else None,
                            majority=int((a>=.5).sum()),unique=len(np.unique(y*480+x))))
    assert results
    return results

def subset(data,keep):
    return tuple(q[keep] for q in data)

def actor(job):
    name,run,include=job
    space();torch.set_num_threads(1)
    fit,checkset,seed,dev=inputs(name)
    # Deliberately labelled in-sample sensitivity experiment. Does not affect ranking or selection.
    use=fit+checkset if include else fit
    random_seed=SEED+int(name[1:])
    rng=np.random.default_rng(random_seed)
    order=np.concatenate([rng.permutation(len(use)) for _ in range(STEPS//len(use)+1)])[:STEPS]
    chosen,direction,eligible,seen=choose(fit,seed)
    keep=np.ones(len(seed[2]),bool);keep[chosen]=False
    def metrics(data):
        return dict(metrics=score(data,checkset),examples=at_cases(name,data,checkset))
    results={'initial':metrics(seed),'remove':metrics(subset(seed,keep))}
    if not include:
        results['remove_all_conflict']=metrics(subset(seed,~eligible))
    # Verify the historical raster EXACTLY on its own saved projection. The new
    # differentiable projector has a separate subpixel calibration check in model.py.
    historical=ref.merge([ref.score(d,seed[2]) for d in checkset])[0]
    for k,m in historical.items():
        z=source['actors'][name]['scores']['limited'][k]
        assert m==z,(name,k,m,z)
    folder=Y/run/name;folder.mkdir(parents=True,exist_ok=True)
    for arm in (['fixed','move','directed'] if include else ARMS):
        init,anchor=start(arm,seed,chosen,direction,rng)
        post=metrics(init) if arm not in ('fixed','move') else None
        final,trace=fit_arm(arm,init,anchor,use,order)
        results[arm]=dict(metrics(final),post=post,trace=trace,points=len(final[2]))
        path=folder/(arm+'.npz')
        np.savez(path,pos=final[0].numpy(),sigma=final[1].numpy(),params=final[2])
        results[arm]['hash']=sha(path)
    doc=dict(actor=name,selected=len(chosen),eligible=int(eligible.sum()),seed=len(seed[2]),
        positives=int((seen[:,0]>=2).sum()),negatives=int((seen[:,1]>=2).sum()),
        selection=hashlib.sha256(chosen.tobytes()).hexdigest(),max_initial_drift=dev,
        arms=results,fit=[v['key'] for v in use],check=[v['key'] for v in checkset],included=include)
    blob(folder/'summary.json',doc)
    return name

def main():
    run=sys.argv[1]
    assert run in ('pilot','test','test_complete','replay','sensitivity')
    warm=run in ('pilot','sensitivity')
    names=['a1','a17','a3','a9'] if warm else sorted(fixed)
    root=Y/run;root.mkdir(exist_ok=True)
    assert not (root/'done.json').exists()
    error=check()
    print('analytic gradients PASS',error,space(),flush=True)
    model()
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name in pool.map(actor,[(n,run,run=='sensitivity') for n in names]):
            print(name,round(time.monotonic()-start,2),space(),flush=True)
    rows=[read(root/a/'summary.json') for a in names]
    for row in rows:
        a=row['actor']
        if run=='replay':assert row==read(Y/'test_complete'/a/'summary.json')
        if run=='test_complete' and (Y/'test'/a/'summary.json').exists():assert row==read(Y/'test'/a/'summary.json')
        if run in ('test','test_complete') and (Y/'pilot'/a/'summary.json').exists():assert row==read(Y/'pilot'/a/'summary.json')
        if run=='sensitivity':assert row['selection']==read(Y/'pilot'/a/'summary.json')['selection']
    info=dict(code={f:sha(HERE/f) for f in ['spatial.cpp','study.py','model.py','coordinates.py']},
         source=sha(V/'evidence.json'),steps=STEPS,gradient_error=error,rows=rows,seconds=time.monotonic()-start)
    blob(root/'done.json',info)
    print('PASS',run,info['seconds'],flush=True)
if __name__=='__main__':main()
