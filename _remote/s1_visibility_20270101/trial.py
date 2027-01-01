"""Paired new-seed shape fitting. No old checkpoint, RGB, or composited-scene inputs."""
from pathlib import Path
import sys,ctypes as C,time,os,json,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
cpus=os.sched_getaffinity(0)
from prepare import H,X,N,cfg,space,read,sha,blob,load,np,cv2
import gates
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
os.sched_setaffinity(0,cpus)
from policy import ARMS,BINS,BETA,FLOOR,EPS,RAMP,bucket
thin=sys.argv[1:]==['--thin']
limited=thin or sys.argv[1:]==['--limited']
protected=limited or sys.argv[1:]==['--guarded']
assert protected or not sys.argv[1:]
if protected:ARMS=('control','silhouette','guard_only','guarded')
if limited:ARMS=('control','thin' if thin else 'limited')
base_dir={'1':X/'replay','2':X/'verified'}.get(os.environ.get('REPLAY'),X)
dest=base_dir/('thin' if thin else 'limited' if limited else ('guarded' if protected else 'paired'))
evidence=X/('contour' if protected else 'witness')
receipt=read(evidence/'manifest.json')
assert receipt['source']==sha(H/('contour.py' if protected else 'witness.py'))
if protected:assert receipt['witness']==sha(X/'witness/manifest.json')
ptr=C.c_void_p
lib=C.CDLL(str(dest/'support.so')).run
lib.restype=C.c_double
lib.argtypes=[C.c_int]*3+[ptr]*7
W=480;Y=320
def run(p,x,z,t=None,w=None):
    assert x.shape==(len(p),2) and p.shape==(len(p),6) and (t is None)==(w is None)
    assert p.dtype==z.dtype==np.float32 and x.dtype==np.float64 and z.shape==(Y,W)
    if t is not None:assert t.shape==w.shape==z.shape and t.dtype==w.dtype==z.dtype
    buf=np.empty((3,Y,W),dtype='d');grad=None if t is None else np.zeros_like(x)
    args=[p,x,t,w,z,grad,buf]
    assert all(a is None or a.flags.c_contiguous for a in args)
    val=lib(len(p),W,Y,*[a.ctypes.data if a is not None else None for a in args])
    if t is None:return -np.expm1(-buf[:2])
    assert np.isfinite(grad).all() and np.isfinite(val)
    return val,grad
def test():
    p=np.array([[21,19,4,4.,1.,7],[22,20,20,6.,.4,4]],'f')
    x=np.array([[-1.,.2],[-2.,-.15]],'d')
    t=np.zeros((Y,W),'f');w=t.copy();z=t.copy()
    t[19,21]=1;t[20,22]=-1;w[19,21]=.25;w[20,22]=.5;w[16,22]=.3;z[20,22]=10
    t[19,21]=2;t[20,21]=-3;t[18,20]=-4;w[20,21]=.2;w[18,20]=.2
    if thin:t[t<0]-=10
    val,g=run(p,x,z,t,w)
    for j in range(4):
        dx=np.zeros_like(x);dx.flat[j]=1.e-6
        a=run(p,x+dx,z,t,w)[0];b=run(p,x-dx,z,t,w)[0]
        assert abs((a-b)/2.e-6-g.flat[j])<1.e-7
    a,front=run(p,x,z)
    assert 0<front[20,22]<a[20,22] and not front[19,21]
    assert (run(p[:1],x[:1],z)[0][20,22]-front[20,22])**2<1e-12
    assert not run(p[:0],x[:0],z).any()
    print('analytic derivatives, empty actor, foreground and behind-return test PASS',flush=True)

def objective(data,arm):
    body=data['body'];known=data['known'];u=data['unknown']
    rim=body&~(cv2.erode(body.astype('B'),np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0)
    w=np.zeros(body.shape,'f'); y=w.copy()
    def give(mask,total,tag,minimum):
        w[mask]+=total/max(int(mask.sum()),minimum)
        y[mask]=tag
    give(body,.7,1,16);give(rim,.3,1,8)
    give(known,.08,0,128)
    if protected and arm in ('guard_only','guarded'):y[rim]=2
    level=(4 if arm in ('silhouette','guarded','limited','thin') else 0) if protected else ARMS.index(arm)
    ty=data['typ']
    used=(ty>0)&(ty<=level)
    # Keep the complete control objective and sampling order invariant.
    assert not (used&(body|known)).any()
    extra=data['weight']*used*(BETA/max(FLOOR,int(body.sum())))
    y[used&(ty!=3)]=-1
    y[used&(ty==3)]=-3 if protected else -2
    y[used&(ty==4)]=-4
    if arm=='thin':y[used]-=10
    return y,w,extra,np.where(rim,w,0.) if limited else None

def fit(x0,fitdata,order,arm):
    x=x0.copy()
    terms=[objective(d,arm) for d in fitdata]
    step=np.array([.09,.035])
    startup=np.zeros_like(x);sq=startup.copy()
    trace=[]
    for it,index in enumerate(order,1):
        d=fitdata[index];y,w,extra,edge=terms[index]
        amount=min(1.,it/RAMP)*extra
        if arm in ('limited','thin'):
            val,base=run(d['proj'],x,d['stop'],y,w)
            neg,grad=run(d['proj'],x,d['stop'],y,amount)
            _,protect=run(d['proj'],x,d['stop'],np.full_like(y,3.),edge)
            # Cancel only opposing shrinkage. Never create additional outward force.
            der=base+np.where(grad*protect<0,np.sign(grad)*np.maximum(0.,abs(grad)-3*abs(protect)),grad)
            val+=neg
        else:
            val,der=run(d['proj'],x,d['stop'],y,w+amount)
        # Same weak shape prior in all arms. Original LiDAR positions cannot drift.
        der[:,1]+=.002*x[:,1]/len(x)
        startup=.9*startup+.1*der
        sq=.99*sq+.01*der*der
        direction=startup/(1-.9**it)/(np.sqrt(sq/(1-.99**it))+1e-9)
        x-=step*direction
        x[:,1]=x[:,1].clip(-1.6,1.6); x[:,0]=x[:,0].clip(-8,5)
        if it in (1,24,72,144):trace.append([it,val,float(np.median(np.exp(x[:,1])))])
    return x,trace

def add(out,name,data):
    d=out.setdefault(name,[0,0])
    d[0]+=float(np.sum(data,dtype='d'));d[1]+=int(data.size)
def score(d,x):
    occ,front=run(d['proj'],x,d['depth'])
    body=d['body'];core=cv2.erode(body.astype('B'),np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    o={}
    for key,m in [('core',core),('rim',body&~core),('full',body),('unknown',d['unknown']),('exterior',d['scene']),
                  ('far',d['far']),('band',d['near']),('other',d['other']),('outer9',d['near']|d['far'])]:
        add(o,key,occ[m])
    add(o,'ray',front[d['beam']]);add(o,'ray_outside9',front[(d['depth']>0)&~d['near']]);add(o,'ray_full',front[d['depth']>0]);add(o,'majority',front[d['beam']]>=.5)
    for op in ['left','right']:
        if op not in d:continue
        a,f=run(d[op],x,d['block_depth'])
        for l,im in [('arrive',a),('old',a),('blocked',f),('overlap',a)]:
            pix=d[op+'_'+('blocked' if l=='overlap' else l)]
            if l=='blocked':assert (d['block_depth'].ravel()[pix]>0).all()
            add(o,l,im.ravel()[pix])
    return o
def merge(rows):
    o={}
    for r in rows:
        for k,(v,n) in r.items():
            d=o.setdefault(k,[0.,0]);d[0]+=v;d[1]+=n
    return {k:(float(v/n) if n else None) for k,(v,n) in o.items()},{k:n for k,(v,n) in o.items()}
def actor(name):
    space();path=X/name
    info=read(path/'meta.json')
    assert info==read(X/'fixed.json')['actors'][name]
    train=[];check=[];keys=[]
    folder=dest/name;folder.mkdir(exist_ok=True)
    test_times={v['i'] for v in info['views'] if not v['fit']}
    with np.load(path/'seeds.npz') as z:assert not set(z['raw'])&test_times
    code=int(name[1:])+1
    laser=N.parent/'s1_mask_roster_20261230/laser'
    laserfiles=read(laser/'index.json')['files']
    views=read(N/'runtime/views.json')
    for v in info['views']:
        z=load(path/v['file'],v['sha'])
        if v['fit']:
            assert min(abs(t-v['i']) for t in test_times)>2
            f=v['file']
            w=load(evidence/f,receipt['files'][f]['sha'])
            assert np.array_equal(z['body'],(w['ids']==code)&w['valid'])
            b=bucket(np,w['z']); stop=np.asarray(BINS,'f')[b]
            z.update(typ=w['typ'],weight=w['weight'],stop=np.where(b>=0,stop,0.).astype('f'))
            train.append(z)
        else:
            if v['edit']:
                f=v['file'];lf=load(laser/f,laserfiles[f])
                row=views[3*v['i']+v['k']];assert sha(row['depth'])==row['input_sha256']['depth']
                with np.load(row['depth']) as nz:direct=nz['depth'].astype('f')
                direct=np.where(direct>0,direct,np.inf)
                keep=lf['ev_track']!=code
                np.minimum.at(direct,(lf['ev_y'][keep],lf['ev_x'][keep]),lf['ev_z'][keep])
                z['block_depth']=np.where(np.isfinite(direct),direct,0.).astype('f')
            check.append(z);keys.append((v['i'],v['k']))
    assert len(train)==24 and set(v['i'] for v in info['views'] if v['fit']).isdisjoint(i for i,k in keys)
    rng=np.random.default_rng(cfg['seed']+int(name[1:]))
    order=np.concatenate([rng.permutation(len(train)) for _ in range(6)])
    assert len(order)==cfg['steps']
    x0=np.zeros((info['seeds'],2));x0[:,0]=np.log(.1/.9)
    report={'actor':name,'train':len(train),'check':keys,'seeds':len(x0),'arms':{}}
    for arm in ['initial',*ARMS]:
        x,trace=fit(x0,train,order,arm) if arm!='initial' else (x0,[])
        np.save(folder/(arm+'.npy'),x)
        rows=[score(d,x) for d in check]
        stats,n=merge(rows)
        assert n==report.setdefault('counts',n)
        report['arms'][arm]=dict(metrics=stats,trace=trace,sha=sha(folder/(arm+'.npy')))
        blob(folder/(arm+'.json'),rows)
    blob(folder/'report.json',report)
    return name
def main():
    space();test()
    assert EPS==.001 and not (dest/'results.json').exists()
    meta=read(X/'fixed.json')
    assert meta['source']==sha(H/'prepare.py') and meta['design']==sha(H/'plan.json')
    start=time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for a in pool.map(actor,meta['actors']):
            print('done',a,round(time.time()-start,1),flush=True)
    docs=[read(dest/k/'report.json') for k in meta['actors']]
    assert len(docs)==14
    results={}
    def table(v,a):return {k:v['arms'][a]['metrics'].get(k) for k in gates.METRICS}
    for arm in ARMS[1:]:
        result=gates.assess([dict(actor=v['actor'],baseline=table(v,'control'),candidate=table(v,arm)) for v in docs])
        results[arm]=result
        print(arm,result['pass_screen'],result['reasons'],flush=True)
    blob(dest/'results.json',dict(code={k:sha(H/k) for k in ('trial.py','gates.py','prepare.py','plan.json','prefix.cpp','policy.py','witness.py','contour.py')},
        fixed=sha(X/'fixed.json'),witnesses=sha(evidence/'manifest.json'),actors=docs,screens=results,seconds=time.time()-start))
if __name__=='__main__':main()
