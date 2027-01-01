"""Transient volumetric attenuation experiment. Source tensors are read-only.
No error mask or rendered prediction goes into the fit. Same multiplicative factors
are applied to every camera, including times not used to determine them.
"""
import os,sys,ctypes as ct,time,subprocess,tempfile
from pathlib import Path
CPUS=sorted(os.sched_getaffinity(0))
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import frozen as fr
from frozen import pe,m,torch,np,Y,X,N,V,sha,read,CK
cv2=m.cv2
torch.set_num_threads(1)
os.sched_setaffinity(0,CPUS[-2:])
manifest=read(X/'contour/manifest.json')
assert sha(X/'contour/manifest.json')==read(V/'evidence.json')['cpu']['manifest']
coords=read(Y/'coordinates/manifest.json')['rows']
ids={v['file']:v['sha'] for v in coords}
assert len(ids)==14
S=40
ptr=ct.c_void_p
def build(out):
    for file,dest in [(H/'optics.cpp','fit'),(pe.H/'edge.cpp','replay')]:
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-shared',str(file),'-o',str(out/(dest+'.so'))],check=True)
    f=ct.CDLL(str(out/'fit.so'))
    f.observation.argtypes=[ct.c_int]+[ptr]*4+[ct.c_int];f.observation.restype=ct.c_longlong
    f.optimize.argtypes=[ct.c_int,ct.c_int,ptr,ptr];f.optimize.restype=ct.c_int
    f.reset.argtypes=[];f.reset.restype=None
    trace=ct.CDLL(str(out/'replay.so')).trace
    trace.argtypes=[ct.c_int]*3+[ptr]*2;trace.restype=None
    # Behind-return and off-axis checks with two nearly opaque layers.
    t=np.zeros((320,480),'f');w=t.copy();z=t.copy()
    w[8,8]=1;z[8,8]=5.
    p=np.array([[16,16,2,.96,1,1,1,0,1,0],[16,16,4,.96,1,1,1,0,1,1],[16,16,7,.96,1,1,1,0,1,2]],'f')
    assert f.observation(3,*[a.ctypes.data for a in [p,t,w,z]],0)==2
    x,r=opt(f,3)
    assert x[0]==x[1]<.25 and x[2]==1
    f.reset()
    return f,trace

def opt(f,n):
    a=np.ones(n,'d');r=np.zeros((S+1,3),'d')
    nr=f.optimize(n,S,a.ctypes.data,r.ctypes.data)
    assert np.isfinite(r).all() and np.isfinite(a).all() and (a>=0).all() and (a<=1).all()
    return a,dict(rays=nr,loss=r[::10].tolist(),attenuated=int((a<.9999).sum()),below_half=int((a<.5).sum()))

def observe(f,model,i,k,code):
    q=f'{i:03}_{k}.npz'
    ev=m.read_np(X/'contour'/q,manifest['files'][q]['sha'])
    lab=ev['ids'];body=(lab==code)&ev['valid']
    # Lower bound on body optical depth, upper bound on free space.
    # Never use foreground evidence for a different actor as negative evidence.
    typ=ev['typ'];w=ev['weight'].copy()
    assert not (w[lab!=255]>0).any()
    allow=np.where(typ<3,.02,ev['allow']).astype('f')
    cap=-np.log1p(-allow)
    cap[body]=np.log(.02)
    w[body]=1.
    # Cycle one cell per 2x2 block for the fitting objective. Evaluate every native pixel.
    y,x=np.indices(w.shape)
    w[((x%2)+2*(y%2))!=((i+3*k)%4)]=0.
    z=ev['z']
    stop=np.where((typ==1)|(typ==2),z-.25-.015*z,np.inf).astype('f')
    p=fr.project(model,(i,m.sc.CAMS[k]),code,(0,0,960,640))
    assert np.all(p[:,9]>=0)
    arr=[p,cap,w,stop]
    assert all(a.flags.c_contiguous and a.dtype==np.float32 for a in arr)
    size=f.observation(len(p),*[a.ctypes.data for a in arr],((i//4)+k)%4)
    if size<0:raise MemoryError('more than 180M active projections')
    if size>80000000:print('active splat-ray pairs',size,flush=True)
    return size

def render(trace,p,w,h):
    buf=np.zeros((h,w,20),'f');buf[:,:,[0,7]]=1.
    assert p.flags.c_contiguous
    trace(len(p),w,h,p.ctypes.data,buf.ctypes.data)
    buf[:,:,[0,7]]=abs(buf[:,:,[0,7]])
    assert np.isfinite(buf).all()
    return buf

def evaluate(trace,ctx,full,target,code,name,i,k,scales):
    f=f'{i:03}_{k}.npz';key=i,m.sc.CAMS[k]
    rec,scene,src,_,_=ctx
    _,lab,core,ext,dist,valid=m.neighbors(scene,key)
    pics=m.sc.cv.frame(scene,src,key)
    with np.load(pe.D/('edge_'+f)) as edge:
        rect=x0,y0,w,h=tuple(map(int,edge['rect']));ref=edge['layers']
        assert str(edge['checkpoint'])==CK
    cut=np.s_[y0:y0+h,x0:x0+w]
    gt=pics['real'][cut];native=pics['F20'][cut]
    cloud=pe.project(full,key,code,rect,lab)
    tp=fr.project(target,key,code,rect)
    mask=cloud[:,9]==1
    np.testing.assert_allclose(cloud[mask,:9],tp[:,:9],atol=2e-5)
    ix=tp[:,9].astype('i4')
    region=np.zeros((h,w),bool);file=name+'_'+f
    v=m.read_np(Y/'coordinates'/file,ids[file])
    region[v['yn']-y0,v['xn']-x0]=True
    zones=dict(gray=region,rim=((lab==code)&~core&valid)[cut],body=((lab==code)&valid)[cut],
               near=(ext&(dist<=6))[cut],core=((lab==code)&core&valid)[cut])
    solid=ref[:,:,7]<=.02
    # Compare exactly the same high-coverage coordinates in every arm.
    out={};panels=[gt]
    for arm,factor in scales.items():
        p=cloud.copy()
        if factor is not None:p[mask,3]*=factor[ix]
        a=render(trace,p,w,h)
        if arm=='baseline':
            assert np.max(abs(a[:,:,2]-ref[:,:,2]))<.001
        rgb=np.rint(255*a[:,:,4:7]).clip(0,255).astype('B')
        panels.append(rgb)
        err=cv2.absdiff(gt,rgb).mean(2)
        o=a[:,:,2]
        out[arm]={}
        for region_name,pick in zones.items():
            use=pick&solid
            out[arm][region_name]=dict(n=int(pick.sum()),weight=float(o[pick].sum(dtype='d')),
              majority=int((o[pick]>=.5).sum()),rgb_n=int(use.sum()),mae_sum=float(err[use].sum()),
              undercovered=int(((a[:,:,0]>.02)&pick).sum()))
        if arm=='baseline':
            q=zones['body']|zones['near']
            out['native_mae']=float(cv2.absdiff(native,rgb)[q&solid].mean()) if (q&solid).any() else None
    if (i,k) in ((172,1),(58,2)):
        path=Y/(name+'.png')
        assert cv2.imwrite(str(path),np.hstack(panels)[:,:,::-1])
        out['image']=sha(path)
    return dict(i=i,k=k,rect=rect,stats=out)

def main():
    m.space()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and (N/'scale25/PAUSE_AFTER_STAGE').is_file()
    start=time.time()
    with tempfile.TemporaryDirectory(dir=Y) as tmp:
        f,trace=build(Path(tmp))
        print('toy checks pass',flush=True)
        ctx=m.context()
        b,r,_=pe.c.test.load()
        data=pe.load()
        with torch.no_grad():
            for k,v in data['bank'].items():getattr(b.bank,k).copy_(torch.tensor(v))
        b.bank.enabled_residual=True
        parts={0:pe.prepare(data['static'],slice(None))}
        for a in np.unique(data['dynamic']['owner']):parts[int(a)]=pe.prepare(data['dynamic'],data['dynamic']['owner']==a)
        del data
        full=b,r,parts
        print('loaded',round(time.time()-start,1),m.space(),flush=True)
        result={}
        for name,code,k,first in [('a17',18,2,55),('a1',2,1,167)]:
            f.reset()
            original=parts[code]
            target=b,r,{code:original[:3]}
            views=read(X/'fixed.json')['actors'][name]['views']
            fit=[(v['i'],v['k']) for v in views if v['fit']]
            window=[(i,k) for i in range(first,first+7)]
            assert len(fit)==24 and min(abs(i-j) for i,_ in fit for j,_ in window)>2
            factors={'baseline':None};report={}
            for stage,subset in [('transfer',fit),('local',window)]:
                for i,j in subset:size=observe(f,target,i,j,code)
                factor,meta=opt(f,len(original[0]))
                factors[stage]=factor;report[stage]=dict(meta,entries=size)
                print(name,stage,meta,size,m.space(),flush=True)
            f.reset()
            rows=[]
            for i,j in window:
                rows.append(evaluate(trace,ctx,full,target,code,name,i,j,factors))
                print(name,i,round(time.time()-start,1),m.space(),flush=True)
                m.dump(Y/(name+'_partial.json'),rows)
            result[name]=dict(views=fit,solver=report,frames=rows)
            m.dump(Y/(name+'_completed.json'),result[name])
        assert not torch.cuda.is_initialized() and pe.receipt['checkpoint']==CK
        m.dump(Y/'optics.json',dict(source={p.name:sha(p) for p in (H/'frozen.py',H/'optics.py',H/'optics.cpp',pe.H/'edge.cpp')},
          checkpoint=CK,updates=0,steps=S,results=result,seconds=time.time()-start))
        print('PASS',sha(Y/'optics.json'),m.space())
if __name__=='__main__':main()
