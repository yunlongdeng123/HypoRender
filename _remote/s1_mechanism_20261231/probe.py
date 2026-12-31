"""Frozen G10 actor probes. Inputs are read-only. Raw caches never leave this host."""
import sys, os, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
G=HERE.parent/'s1_geometry_20261231'
sys.path[:0]=[str(HERE),str(G)]
cores=sorted(os.sched_getaffinity(0))
import spatial_split as sp
from spatial_split import c,np,N,rp,photo,e,torch,space,sha,read,project,budget
from build_runtime import save
OUT=N/'probe_v1'
CHECK='97902ed241ba3bd4ef31b126e096882320d700edf5fd6f9498dfd8906ccd2e32'
K='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
def log(*args):
    print(time.strftime('%T'),*args,'rss',round(budget()/1e6),flush=True)
def context(tag,group):
    space()
    OUT.mkdir(exist_ok=True)
    keys=N/'cohort/keys.json'
    assert sha(keys)==K
    a,meta=rp.load('G10')
    info=read(c.out/'color.json')
    assert info['checkpoint']==meta['checkpoint']==CHECK and info['degree']==3
    app=[]
    for name in ['base','coeff']:
        f=c.out/(name+'.bin');v=info['files'][name]
        assert sha(f)==v['hash']
        app.append(np.memmap(f,'f','r',shape=tuple(v['shape'])))
    b,m,_=c.test.load()
    with torch.no_grad():
        for k in ['base_positions','base_quaternions','residual']:
            getattr(b.bank,k).copy_(torch.tensor(a[k]))
    b.bank.enabled_residual=True
    scene=photo.check_inputs()
    root=N/'F10'
    man=read(root/'manifest.json')
    assert man['checkpoint']==CHECK
    actor=1+int(tag[1:])
    take=a['owner']==actor
    feat=torch.tensor(np.concatenate([u[take] for u in app],axis=1)).transpose(1,2)
    cache=(*rp.prepare(a,actor),feat,a['log_sigma'][take].argmax(1))
    data=[]
    for r in read(keys):
        if r['actor']!=tag or r['group']!=group:continue
        key=r['raw'],r['camera'];name=e.filename(key)
        pred=e.image(root/name,man['files'][name]['native'])
        gt=e.gt_at(scene,key)
        (rec,cut,body,core),=[u for u in photo.regions(scene,key) if u[0]['actor']==tag]
        assert rec['pixels_480']==r['pixels_480'] and key[1]=='CAM_FRONT_LEFT'
        data.append((rec,key,body,pred[cut][body],gt[cut][body]))
    data.sort(key=lambda f:f[1][0])
    assert len(data)>1
    log(tag,group,len(data),len(cache[0]),sum(int(f[2].sum()) for f in data))
    return b,m,actor,cache,data
def parts(cache,d):
    x,cov,alpha,long,roots,feat,axis=cache
    n=len(x)
    sel=np.argsort(-long*alpha,kind='stable')[:n//4]
    ids=np.r_[np.arange(n),sel]
    pair=np.r_[sel,np.arange(n,len(ids))]
    xyz=x.numpy()[ids].copy()
    C=cov[ids].copy();a=alpha[ids].copy()
    width=float(np.sqrt(1-d*d))
    a[pair]/=2*width
    g=C[pair,:,axis[ids[pair]]].copy()
    xyz[pair]+=g*d*np.repeat(np.array([-1.,1.],'f'),len(sel))[:,None]
    C[pair,:,axis[ids[pair]]]*=width
    assert np.max(np.abs(C[pair,:,axis[ids[pair]]]**2+(xyz[pair]-x.numpy()[ids[pair]])**2-g**2))<1e-6
    return (torch.from_numpy(xyz),C,a,long[ids],roots[ids],feat[ids],axis[ids]),ids
def put(tag,kind,group,values,stats):
    names=sorted(next(iter(values.values())))
    rows=[]
    for raw,frames in sorted(values.items()):
        assert sorted(frames)==names and len(names)==len(set(names))
        file=OUT/f'{kind}_{group}_{tag}_{raw}.npy'
        x=np.stack([frames[k] for k in names])
        assert x.dtype==np.uint8
        if file.exists():assert np.array_equal(x,np.load(file,allow_pickle=False))
        else:np.save(file,x)
        rows.append(dict(raw=raw,file=file.name,hash=sha(file)))
    doc=dict(actor=tag,group=group,kind=kind,keys=K,checkpoint=CHECK,source=sha(HERE/'probe.py'),
             matrices=sha(G/'color_split.py'),kernel=sha(G/'color_weights.cpp'),projector=sha(G/'spatial_split.py'),
             order=names,rows=rows,stats=stats)
    path=OUT/f'{kind}_{group}_{tag}.json'
    save(path,doc)
    log('sealed',path.name,len(names),sha(path))
def image(x):
    assert np.isfinite(x).all()
    return np.rint(x).clip(0,255).astype('B')
def optimize(frames,values,name,anchor=False,steps=(1,4,16,64)):
    for parity in (0,1):
        train=[f for f in frames if f[0]%2==parity]
        test=[f for f in frames if f[0]%2!=parity]
        A=c.vstack([f[1] for f in train],format='csr')
        j=3 if anchor else 2
        Y=np.concatenate([f[4].astype('f')-f[j] for f in train])
        denom=c.lr/(np.asarray(A.sum(0)).T+c.ridge)
        a=np.zeros((A.shape[1],3),'f')
        for k in range(1,max(steps)+1):
            a+=denom*(A.T@(Y-A@a)-c.ridge*a)
            a.clip(-63.75,63.75,out=a)
            if k in steps:
                for f in test:values[f[0]][name+'_'+str(k)]=image(f[j]+f[1]@a)
        del A
def physical(tag):
    group='left_only'
    b,m,actor,cache,data=context(tag,group)
    values={k[0]:{} for _,k,*_ in data}
    orig={}
    for rec,key,body,native,gt in data:
        cloud=project(cache,b,m,key,actor,rec['xyxy'])
        T0,R0=sp.render(cloud,body)
        orig[key]=T0,R0,cloud[:,2].copy(),cloud[:,11:14].copy()
    stats={}
    for arm,d,lock in [('clone',0,False),('split',.6,False),('ordered',.6,True),('small',.2,False)]:
        child,ids=parts(cache,d)
        frames=[]
        for rec,key,body,native,gt in data:
            raw=key[0]
            cloud=project(child,b,m,key,actor,rec['xyxy'])
            T0,R0,Z0,C0=orig[key]
            def combine(T,R):
                active=(T<.99)&(T0<.99)
                gain=np.divide(1-T0,1-T,out=np.zeros_like(T),where=active)
                base=native+255*(R*gain[:,None]-R0*active[:,None])
                return base,gain
            if arm in ('split','ordered'):
                # Keep new footprints, override only the ordering key or inherited RGB.
                if lock:cloud[:,2]=Z0[ids]
                tmp=cloud.copy()
                tmp[:,11:14]=C0[ids]
                values[raw][arm+'_parent_rgb']=image(combine(*sp.render(tmp,body))[0])
                if not lock:
                    # Depth-order-only intervention on the co-located control.
                    twin=project(parts(cache,0)[0],b,m,key,actor,rec['xyxy'])
                    twin[:,2]=cloud[:,2]
                    values[raw]['order_only']=image(combine(*sp.render(twin,body))[0])
            A,B,T,R=c.sparse(cloud,body)
            del B
            base,gain=combine(T,R)
            A.data*=np.repeat(gain,np.diff(A.indptr))
            assert np.max(np.abs(A.sum(1)))<1.001
            values[raw][arm+'_0']=image(base)
            stats.setdefault(arm,[]).append(dict(raw=raw,alpha_mae=float(np.abs(T-T0).mean()),
                change8=float(np.abs(base-native).mean()),retained=float(A.data.sum(dtype='d')/(1-T0).sum(dtype='d'))))
            frames.append((raw,A,base,native,gt))
        log(tag,arm,'projected',sum(f[1].nnz for f in frames))
        optimize(frames,values,arm)
        if arm in ('clone','split'):
            optimize(frames,values,arm+'_anchor',True,(16,))
            for raw in values:
                old=np.load(N/'spatial'/f'{tag}_{raw:03d}_{arm}.npy',allow_pickle=False)
                assert np.array_equal(old,np.stack([values[raw][arm+'_'+s] for s in ('0','16')])),(raw,arm)
        del frames,A
        log(tag,arm,'done')
    put(tag,'physical',group,values,stats)
if __name__=='__main__':
    os.sched_setaffinity(0,{cores[int(sys.argv[2])%len(cores)]})
    physical(sys.argv[1])
