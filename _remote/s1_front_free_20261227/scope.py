"""Measure the actual spatial reach of the training rays in the held-out disocclusion probe."""
from fixed import *
import numpy as np,tempfile,cv2
from scipy.spatial import cKDTree
from metrics.run import bind as setup
def run(stage):
    test=stage=='check'
    inp=read(A/'front/targets.json')
    path=G/'front/train.npy'
    assert sha(path)==inp['target_sha']
    targets=np.load(path)
    scale=inp['scale']
    mat=np.loadtxt(R/'inputs/transform_matrix.txt')
    pts=[]
    for i in np.unique(targets[:,0]).astype(int):
        with np.load(R/f'cache/camera_{i:03}.npz') as a:
            p=targets[targets[:,0]==i]
            ix=p[:,1].astype(int)
            u=np.c_[ix%480+.5,ix//480+.5,np.ones(len(ix))]
            mtx=a['w2c'].astype(float);z=p[:,2:3]
            w=(u@np.linalg.inv(a['k'].astype(float)).T*z-mtx[:3,3]/scale)@np.linalg.inv(mtx[:3,:3]).T
            pts.append(w)
    ref=cKDTree(np.vstack(pts));assert ref.n==4486
    with tempfile.TemporaryDirectory(dir=G) as temp:
        I,road,_,_,names,labels,_=setup(stage,Path(temp))
        m,sp=I.m,I.sp
        prep,ll=I.logs(names)
        layers=read((LEGACY/'records' if test else A/'records'/stage)/'layers.json')['groups']['front']
        xyz_path=m.H/'world_support.npz';assert sha(xyz_path)==inp['world_sha']
        with np.load(xyz_path) as h:xyz=h['xyz'];raws=h['raws']
        groups=[]
        for i in m.FOUR:
            u,_,before,trial=[m.load(i,1,prep,[row]) for row in ll]
            obs,z,prior,v=road.witnesses()[i,1]
            core=cv2.erode(((u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']).astype('B'),np.ones((5,5),'B'))>0
            y,x=np.where(core&obs)
            C=np.asarray(v['T_source_world_from_camera']);K=np.asarray(v['K'])
            q=(xyz-C[:3,3])@C[:3,:3];t=q[:,2]
            a,b=np.floor((q@K.T)[:,:2]/np.maximum(.1,t)[:,None]).astype(int).T
            ids=np.where((a>=0)&(a<480)&(b>=0)&(b<320)&(t>1)&(t<65)&(abs(raws-i)>=5))[0]
            ids=ids[obs[b[ids],a[ids]]&core[b[ids],a[ids]]]
            key=b[ids]*480+a[ids];order=np.lexsort((t[ids],key));unique=np.r_[True,np.diff(key[order])!=0]
            ix=ids[order[unique]]
            assert np.array_equal(t[ix],z[y,x]) and np.array_equal(a[ix],x) and np.array_equal(b[ix],y)
            # Use actual closest source xyz, not pixel-centre backprojection.
            w=(xyz[ix]@mat[:3,:3].T+mat[:3,3])/scale
            def score(q):
                valid=q['delete_alpha'][y,x]>=.5
                dz=q['delete_z'][y,x]-z[y,x]
                return valid,valid&(abs(dz)<=sp.tol(z[y,x])),valid&(dz< -sp.tol(z[y,x])),dz
            v0,ok0,near0,d0=score(before)
            v1,ok1,near1,d1=score(trial)
            strict=np.zeros_like(obs)
            sy,sx,_=sp.select(u,obs,z,prior)[0]['behind'];strict[sy,sx]=True
            groups.append(dict(raw=np.full(len(x),i),dist=ref.query(w,workers=1)[0],strict=strict[y,x],
                ok0=ok0,ok1=ok1,near0=near0,near1=near1,common=v0&v1,d0=d0,d1=d1))
        a={k:np.hstack([g[k] for g in groups]) for k in groups[0]}
        assert len(a['raw'])==4434 and sum(a['strict'])==695
        assert int(sum(a['ok0']))==layers['total'][names[2]]['accurate']
        assert int(sum(a['ok1']))==layers['total'][names[2] if test else stage]['accurate']
        def stats(mask):
            q=mask&a['common']
            def both(key):return [int(a[key+str(k)][mask].sum()) for k in range(2)]
            def stat(fn):return [float(fn(a['d'+str(k)][q])) for k in range(2)] if q.any() else None
            return dict(n=int(mask.sum()),valid_common=int(q.sum()),accurate=both('ok'),too_near=both('near'),
               gained=int((mask&~a['ok0']&a['ok1']).sum()),lost=int((mask&a['ok0']&~a['ok1']).sum()),
               signed=stat(np.mean),mae=stat(lambda v:np.mean(abs(v))),p95=stat(lambda v:np.percentile(abs(v),95)))
        dist=a['dist']
        masks={'all':dist>=0,'within10':dist<=.1,'10to25':(dist>.1)&(dist<=.25),'25to50':(dist>.25)&(dist<=.5),'over50':dist>.5}
        result=dict(mode=stage,code=sha(__file__),target_sha=inp['target_sha'],models=labels[2:],
            definition='Euclidean distance in metres between the physical reference return and nearest legacy training pixel centre backprojected at the median road depth. Stratification only. The two sets can share the same training road returns. Signed, MAE and P95 in metres on common deletion alpha >=0.5. Counts on fixed independent-of-prediction support.',
            groups={h:stats(q) for h,q in masks.items()},strict={h:stats(q&a['strict']) for h,q in masks.items()},
            by_raw={int(i):stats(a['raw']==i) for i in m.FOUR},distance=np.percentile(dist,[10,50,90]).tolist())
        for k,v in result['groups'].items():print(k,v['n'],v['accurate'],v['too_near'],v['mae'])
        if test:assert all(u['lost']==u['gained']==0 for u in result['groups'].values())
        save(A/'records'/('scope_check.json' if test else stage+'/scope.json'),result)
if __name__=='__main__':run(sys.argv[1])
