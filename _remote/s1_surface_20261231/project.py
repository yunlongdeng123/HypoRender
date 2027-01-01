"""Joint support G10 / Omni40, real pose, native exposure and appearance."""
from pathlib import Path
import sys,os,subprocess,ctypes as ct,tempfile
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'s1_mechanism_20261231')]
import probe as p
from probe import c,N,torch,np,read,sha,sp,rp
from optics import rays,shape_stats,tighten,concentrate
from extract import D,OMNI,PLAN,seal
from scipy.ndimage import binary_erosion
from scipy.special import expit
from functools import lru_cache
assert D==N/'probe_v3'
def all_weights():
    src=(p.G/'color_weights.cpp').read_text()
    assert src.count('if(val<1.e-3f)continue;')==1
    src=src.replace('if(val<1.e-3f)continue;','')
    # Stop the ray as in the renderer, retain the actual remaining transmittance.
    assert src.count('trans[j]=0;')==1 and src.count('return count;')==1
    src=src.replace('trans[j]=0;','trans[j]=-trans[j];').replace(
        'return count;', 'for(int j=0;j<npix;j++)trans[j]=std::abs(trans[j]); return count;')
    with tempfile.TemporaryDirectory(dir=D) as folder:
        lib=Path(folder)/'all.so'
        subprocess.run(['g++','-O3','-shared','-fPIC','-x','c++','-','-o',str(lib)],input=src.encode(),check=True)
        fn=ct.CDLL(str(lib)).splat
        fn.argtypes=c.kernel.argtypes
        fn.restype=c.kernel.restype
        c.kernel=fn
@lru_cache(None)
def cameras():
    f=N.parent/'scene065_consistency_20261221/omni/plan.json'
    assert sha(f)==PLAN
    return {(v['raw'],v['camera']):v for v in read(f)['rows']}
def calibration(key,box):
    v=cameras()[key]
    assert v['image_index']==3*key[0]+1 and abs(v['native_frame_normed_time']-key[0]/198)<1e-6
    K=np.diag([2.,2.,1.])@v['K']
    np.testing.assert_allclose(K,rp.cal[key],rtol=0,atol=1.e-7)
    K[:2,2]-=np.asarray(box[:2])+.5
    return np.asarray(v['T_omnire_from_camera']),K
def omni_prepare(tag):
    x=read(H/'binding.json')
    assert x['model']==OMNI and x['extract']==sha(H/'extract.py')
    f=D/(tag+'.npz')
    assert x['nodes'][tag]['sha']==sha(f)
    with np.load(f,allow_pickle=False) as z:a=dict(z)
    a['L']=rp.rotation(a['_quats'])*np.exp(a['_scales'])[:,None]
    a['sh']=torch.from_numpy(np.concatenate((a['_features_dc'][:,None,:],a['_features_rest']),1)).transpose(1,2)
    a['aff']=np.array(x['aff'],'f')
    return a
def omni(a,key,cam,K):
    i=key[0]
    assert a['instances_fv'][i]
    R=rp.rotation(a['instances_quats'][i])
    rel=a['_means']@R.T+a['instances_trans'][i]-cam[:3,3]
    pos=rel@cam[:3,:3]
    L=(cam[:3,:3].T@R)@a['L']
    assert pos[:,2].min()>.2
    uvz=pos@K.T;uvz[:,:2]/=uvz[:,2:]
    rgb=(c.fn(3,a['sh'],torch.nn.functional.normalize(torch.tensor(rel,dtype=torch.float32),dim=1))+.5).clip(0.,1.).numpy()
    cloud=np.zeros((len(pos),15),'f')
    cloud[:,:3]=uvz;cloud[:,3]=expit(a['_opacities'].ravel());cloud[:,11:14]=rgb
    cloud[:,4:9]=shape_stats(uvz,L,K)[0]
    return cloud,L
@torch.no_grad()
def ours(b,m,actor,cache,key,box):
    cloud=p.project(cache,b,m,key,actor,box)
    s=b.rolling.rows[key];j=b.bank.index[actor]
    cam=c.test.view(*key,np.asarray(s['c2w']),s['t'],False)
    _,q,av=b.bank.pose_for(cam)
    assert av[j] and b.scale>0
    L=(s['axes'].numpy().T@rp.rotation(q[j].numpy())).astype('d')@cache[1]/b.scale
    return cloud,L
def evaluate(cloud,L,K,body,native=None):
    size,cond,sm=shape_stats(cloud[:,:3].astype('d'),L,K)
    np.testing.assert_allclose(size[:,:2],cloud[:,4:6],rtol=.0003,atol=.0002)
    A,B,T,R=c.sparse(cloud,body)
    del B
    mass=np.asarray(A.sum(1)).ravel()
    assert np.abs(1-T-mass).max()<.0003
    assert np.abs(A@cloud[:,11:14]-R).max()<.0001
    fields,_=rays(A,cloud,body,cond,sm)
    variants={};stats={}
    if native is not None:
        def apply(name,col,ok):
            delta=255*(col-R)
            delta[~ok]=0
            variants[name]=p.image(native+delta)
            stats[name]=float(ok.mean())
        apply('mix',concentrate(A,cloud[:,11:14]),mass>.01)
        for name in ['smaller','thinner']:
            alt=cloud.copy()
            alt[:,4:9]=shape_stats(cloud[:,:3].astype('d'),tighten(L,name),K)[0]
            T2,R2=sp.render(alt,body)
            ok=(mass>.01)&(T2<.99)
            gain=np.divide(1-T,1-T2,out=np.zeros_like(T),where=ok)
            apply(name,R2*gain[:,None],ok)
    return fields,mass,R,variants,stats
def run(tag,group,limit=False):
    b,m,actor,cache,data=p.context(tag,group)
    a=omni_prepare(tag)
    ref=p.e.WORK/'Omni40';files=read(ref/'manifest.json')['files']
    rows=[]
    for r,key,body,native,gt in (data[:1] if limit else data):
        i=key[0]
        box=r['xyxy'];x,y,u,v=box
        f=p.e.filename(key)
        old=p.e.image(ref/f,files[f]['native'])[y:v,x:u][body]
        camera,K=calibration(key,box)
        our,ma,Ra,variants,stats=evaluate(*ours(b,m,actor,cache,key,box),K,body,native)
        other,mb,Rb,_,_=evaluate(*omni(a,key,camera,K),K,body)
        Rb=Rb@a['aff'][:,:3].T+a['aff'][:,3]
        interior=binary_erosion(body,structure=np.ones((9,9),bool))[body]
        ok=(ma>.98)&(mb>.98)&interior
        assert ok.sum()>10
        d=dict(actor=tag,raw=i,group=group,n=int(ok.sum()),interior=int(interior.sum()),arms=stats)
        for name,z,alpha,signal,given in [('G10',our,ma,Ra,native),('Omni40',other,mb,Rb,old)]:
            err=np.abs(given[ok]-np.clip(signal[ok]*255,0,255))
            field={k:float(np.median(v[ok])) for k,v in z.items()}
            field.update(mae=float(err.mean()),p90_neff=float(np.quantile(z['neff'][ok],.9)),
                alpha=float(alpha[interior].mean()),over10=float((z['neff'][ok]>10).mean()))
            assert np.isfinite(list(field.values())).all()
            d[name]=field
        if limit:print(d,flush=True);return
        file=D/f'{group}_{tag}_{i}.npy'
        vals=np.stack([variants[k] for k in ('mix','smaller','thinner')])
        if file.exists():assert np.array_equal(np.load(file,allow_pickle=False),vals)
        else:np.save(file,vals)
        d.update(file=file.name,sha=sha(file))
        rows.append(d)
        if len(rows)%5==1:p.log(i,tag,d['n'],d['G10']['mae'],d['Omni40']['mae'])
    seal(H/f'z_{group}_{tag}.json',dict(rows=rows,order=['mix','smaller','thinner'],checkpoint=p.CHECK,
        nodes=[len(cache[0]),len(a['_means'])],keys=p.K,plan=PLAN,
        code={f.name:sha(f) for f in [H/'project.py',H/'binding.json',H/'optics.py',p.G/'color_weights.cpp',
            p.G/'color_split.py',p.G/'spatial_split.py',p.HERE/'probe.py']}))
if __name__=='__main__':
    os.sched_setaffinity(0,{p.cores[int(sys.argv[1])]})
    assert read(N/'STOP_AT_10000.json')['checkpoint']==p.CHECK and (N/'PAUSE_AFTER_STAGE').exists()
    all_weights()
    for spec in sys.argv[2:]:
        if spec=='test':continue
        for group in ['left_only','left_paired']:
            if spec=='a11' and group=='left_only':continue
            run(spec,group,'test' in sys.argv)
