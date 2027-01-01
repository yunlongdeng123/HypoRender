"""Frozen 20K counterfactual on the two pre-registered exterior gray-pixel sets.
All point parameters, per-pixel layers and indices stay on the experiment volume.
The CPU pass reconstructs joint transmittance, not post-edit RGB or a retrained scene.
"""
import os,sys,ctypes as ct,subprocess,time,tempfile,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
Y=Path(os.environ['Y'])
V=H.parent/'s1_visibility_20270101'
sys.path[:0]=[str(H.parent/'s1_review20_20270101/edges'),str(H.parent/'s1_health20_20270101')]
import project_edges as pe
from project_edges import N,c,read,sha,rp,torch,np,free,expit
import movies as m
X=N.parent/V.name
CK='084ec2511c6e08eecdd118aa2e64953a1ded7a675f2c37085754d31afc74b4b5'
def prepare(pack,take):
    return (torch.tensor(pack['xyz'][take]),rp.rotation(pack['rotation'][take])*np.exp(pack['log_sigma'][take])[:,None,:],
            expit(pack['logit'][take,0]))

# Derived from the native physical projection of project_edges.py, retaining target IDs.
@torch.no_grad()
def project(model,key,target,crop):
    b,m,parts=model
    x0,y0,w,h=crop
    s=b.rolling.rows[key]
    cam=c.test.view(*key,np.asarray(s['c2w']),s['t'],False)
    K=rp.cal[key]
    positions,q,av=b.bank.pose_for(cam)
    omega=m.angular(b.bank,cam,q)
    velocity=b.bank.velocity_for(cam)
    out=[]
    for actor,(pos,cov,opacity) in parts.items():
        if actor:
            j=b.bank.index[actor]
            if not av[j]:continue
            rot=rp.rotation(q[j].numpy())
            world=pos@torch.tensor(rot.T)
            rel=world+positions[j]-s['centre']
            vel=.2*velocity[j]+torch.linalg.cross(omega[j].expand_as(world),world)
            motion=vel@s['axes']
        else:
            rot=np.eye(3,dtype='f')
            rel=pos-s['centre']
            motion=None
        cpos,_=m.solve(rel@s['axes'],motion,s,b.scale,False)
        good=np.flatnonzero((cpos[:,2].numpy()>.2*b.scale)&(opacity>=1./255))
        if not len(good):continue
        x,y,z=cpos.numpy()[good].T
        x=x/z;y=y/z
        u=x*K[0,0]+K[0,2]-.5;v=y*K[1,1]+K[1,2]-.5
        L=(s['axes'].numpy().T@rot).astype('d')
        # Clamp perspective derivatives for off-frustum centers as in the Gaussian rasterizer.
        x=x.clip(-1.3*480/K[0,0],1.3*480/K[0,0])
        y=y.clip(-1.3*320/K[1,1],1.3*320/K[1,1])
        aa=(L[0]-x[:,None]*L[2])*(K[0,0]/z)[:,None]
        bb=(L[1]-y[:,None]*L[2])*(K[1,1]/z)[:,None]
        aa=np.einsum('ij,ijk->ik',aa,cov[good]);bb=np.einsum('ij,ijk->ik',bb,cov[good])
        a=(aa*aa).sum(1)+.3;d=(aa*bb).sum(1);f=(bb*bb).sum(1)+.3
        keep=(u+3.4*np.sqrt(a)>=x0)&(v+3.4*np.sqrt(f)>=y0)&(u-3.4*np.sqrt(a)<x0+w)&(v-3.4*np.sqrt(f)<y0+h)
        if not keep.any():continue
        ids=good[keep]
        a,d,f,u,v,z=[t[keep] for t in (a,d,f,u,v,z)]
        det=a*f-d*d
        assert det.min()>0
        # Integer IDs exact in float32 for fewer than 2**24 Gaussians per actor.
        idx=ids if actor==target else np.full(len(ids),-1)
        out.append(np.column_stack((u-x0,v-y0,z/b.scale,opacity[ids],np.sqrt(a),np.sqrt(f),
                                    f/det,-d/det,a/det,idx)))
    cloud=np.concatenate(out)
    cloud=np.ascontiguousarray(cloud[cloud[:,2].argsort(kind='stable')],dtype='f')
    assert cloud.shape[1]==10 and np.isfinite(cloud).all()
    assert cloud[:,9].max()<len(parts[target][0])<2**24
    return cloud

def render(trace,cloud,mask,drop):
    mask=np.ascontiguousarray(mask,dtype='B')
    h,w=mask.shape
    out=np.zeros((h,w,2),'f');out[:,:,0]=1.
    mass=np.zeros((len(drop),3),dtype='d')
    assert drop.flags.c_contiguous and drop.dtype==np.uint8 and mask.max()<=3
    trace(len(cloud),w,h,*[x.ctypes.data for x in (cloud,mask,drop,out,mass)])
    own=out[:,:,1]
    assert np.isfinite(out).all() and np.max(own)<=1.0001
    np.testing.assert_allclose(mass.sum(0),[own[mask==j].sum(dtype='d') for j in (1,2,3)],atol=.0001,rtol=.00001)
    return own,mass

def analyze(ctx,model,trace,meta,i,k,name,n):
    rec,scene,src,_,_=ctx
    code=int(name[1:])+1
    zero=np.zeros(len(model[2][code][0]),'B')
    selected=zero.copy()
    info=meta['actors'][name]
    held={r['i'] for r in info['views'] if not r['fit']}
    checks=[(r['i'],r['k']) for r in info['views'] if r['fit']]
    assert len(set(checks))==24 and i in held and all(min(abs(t-s) for s in held)>2 for t,_ in checks)
    by_time={};rows=[];tic=time.monotonic()
    for j,(t,q) in enumerate([(i,k)]+checks):
        free()
        f=f'{t:03}_{q}.npz';key=t,m.sc.CAMS[q]
        ids,lab,core,ext,dist,valid=m.neighbors(scene,key)
        body=(lab==code)&valid
        assert body.any()
        label=np.where(body,np.where(core,2,1),0).astype('B')
        if not j:
            a=m.read_np(m.D/'layers'/f,rec['files'][f]['sha'])
            pics=m.sc.cv.frame(scene,src,key)
            with np.load(pe.D/('edge_'+f),allow_pickle=False) as edge:
                x0,y0,w,h=map(int,edge['rect'])
                assert str(edge['checkpoint'])==CK
                ref=edge['layers'][:,:,2]
            yy,xx=np.indices(ext.shape)
            gray=(xx>=x0)&(xx<x0+w)&(yy>=y0)&(yy<y0+(120 if q==1 else h))
            gray&=(dist<=6)&m.sc.bg.error(pics['real'],pics['F20'])[2]&ext&(a['prob'][1]>=.5)
            assert gray.sum()==n and not (gray&body).any()
            orig=ref[gray[y0:y0+h,x0:x0+w]]
            label[gray]=3
        y,x=np.nonzero(label)
        l,u=int(x.min()),int(y.min())
        crop=(l,u,int(x.max()+1-l),int(y.max()+1-u))
        cut=label[u:u+crop[3],l:l+crop[2]]
        cloud=project(model,key,code,crop)
        before,mass=render(trace,cloud,cut,zero)
        if not j:
            area=cut==3
            max_error=float(np.abs(before[area]-orig).max())
            assert max_error<.001,(name,max_error)
            gray_mass=mass[:,2].copy()
            ranked=np.argsort(-gray_mass,kind='stable')
            nsel=1+np.searchsorted(np.cumsum(gray_mass[ranked]),.95*gray_mass.sum())
            selected[ranked[:nsel]]=1
            chosen=selected.astype(bool)
            assert gray_mass.sum()>0 and gray_mass[chosen].sum()>=.95*gray_mass.sum()
        after,_=render(trace,cloud,cut,selected)
        def stat(pixels):
            a=before[pixels];b=after[pixels]
            return dict(count=len(a),before=float(a.sum(dtype='d')),after=float(b.sum(dtype='d')),
                majority_before=int((a>=.5).sum()),majority_after=int((b>=.5).sum()),lost_majority=int(((a>=.5)&(b<.5)).sum()))
        row=dict(raw=t,cam=q,body=stat((cut==1)|(cut==2)),rim=stat(cut==1),core=stat(cut==2),
                 visible_body_mass=float(mass[chosen,:2].sum()))
        if not j:
            row['gray']=stat(cut==3)
            anchor=row
        else:
            rows.append(row)
            # Each acquisition time votes at most once, including co-visible cameras.
            by_time.setdefault(t,np.zeros((nsel,3),'d'))
            by_time[t]=np.maximum(by_time[t],np.column_stack((mass[chosen,:2],mass[chosen,:2].sum(1))))
        if j%6==0:print(name,j,'of',len(checks),round(time.monotonic()-tic,2),flush=True)
    seen=np.stack(list(by_time.values()))
    # Per-time max by region, separately. Body maxima use summed region mass
    # at each camera before reducing, to avoid pooling weak hits across cameras.
    def hits(x):
        z=gray_mass[chosen]
        return dict(n=int(x.sum()),share=float(z[x].sum()/z.sum()),share_all=float(z[x].sum()/gray_mass.sum()))
    evidence={}
    for kind,col in [('body',2),('rim',0),('core',1)]:
        a=seen[:,:,col]
        evidence[kind]=dict(any_mass=hits(a.sum(0)>0),one_px_once=hits((a>=1).any(0)),
            one_px_repeat=hits((a>=1).sum(0)>=2),quarter_px_repeat=hits((a>=.25).sum(0)>=2))
    pooled={}
    for group in ['body','rim','core']:
        totals={key:sum(r[group][key] for r in rows) for key in rows[0][group]}
        for key in ['before','after']:
            totals['mean_'+key]=totals[key]/totals['count'] if totals['count'] else None
        pooled[group]=totals
    report=dict(name=name,actor_count=len(zero),contributors=int((gray_mass>0).sum()),selected=int(nsel),
        share=float(gray_mass[chosen].sum()/gray_mass.sum()),anchor=anchor,reference_max_error=max_error,
        distinct_fit_times=len(by_time),fit_evidence=evidence,pooled=pooled,views=rows)
    print('anchor',name,report['selected'],anchor['gray'],evidence['body'],pooled['body'],flush=True)
    return report

def main():
    free();m.space()
    assert Y.is_dir() and __debug__ and pe.N==m.N and pe.receipt['checkpoint']==CK
    ctx=m.context()
    assert ctx[0]['checkpoint']==CK and sha(X/'fixed.json')==read(V/'evidence.json')['seed_contract']
    meta=read(X/'fixed.json')
    torch.set_num_threads(1)
    b,rolling,_=c.test.load()
    print('read verified checkpoint',flush=True)
    data=pe.load()
    with torch.no_grad():
        for k,v in data['bank'].items():getattr(b.bank,k).copy_(torch.tensor(v))
    b.bank.enabled_residual=True
    parts={0:prepare(data['static'],slice(None))}
    for k in np.unique(data['dynamic']['owner']):parts[int(k)]=prepare(data['dynamic'],data['dynamic']['owner']==k)
    del data
    with tempfile.TemporaryDirectory(dir=Y) as tmp:
        lib=str(Path(tmp)/'frozen.so')
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-shared',str(H/'frozen.cpp'),'-o',lib],check=True)
        fn=ct.CDLL(lib).trace;fn.restype=None
        fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
        rows=[analyze(ctx,(b,rolling,parts),fn,meta,*spec) for spec in [(172,1,'a1',196),(58,2,'a17',209)]]
    assert not torch.cuda.is_initialized()
    m.dump(Y/'frozen.json',dict(checkpoint=CK,updates=0,projection='joint CPU 960x640 physical',
        provenance={p.name:sha(p) for p in [H/'frozen.py',H/'frozen.cpp',X/'fixed.json',Path(pe.__file__),Path(m.__file__)]},rows=rows))
    print('PASS',sha(Y/'frozen.json'),m.space())
if __name__=='__main__':main()
