"""Do failed right-road samples project to the static free-space constraint? Diagnostics only."""
from fixed import *
import tempfile,cv2,numpy as np
from scipy.spatial import cKDTree
from metrics.run import bind as setup
def run(stage):
    check=stage=='check'
    inp=read(A/'front/targets.json')
    path=G/'front/train.npy'
    assert sha(path)==inp['target_sha']
    targets=np.load(path)
    scale=inp['scale']
    mat=np.loadtxt(R/'inputs/transform_matrix.txt')
    pts=[];rays=[]
    for i in np.unique(targets[:,0]).astype(int):
        with np.load(R/f'cache/camera_{i:03}.npz') as a:
            p=targets[targets[:,0]==i]
            ix=p[:,1].astype(int)
            u=np.c_[ix%480+.5,ix//480+.5,np.ones(len(ix))]
            mtx=a['w2c'].astype(float);z=p[:,2:3];P=a['k'].astype(float)
            w=(u@np.linalg.inv(P).T*z-mtx[:3,3]/scale)@np.linalg.inv(mtx[:3,:3]).T
            pts.append(w)
            bottom=np.zeros(480*320)
            bottom[ix]=p[:,2]-(.15+.025*p[:,2])
            low=bottom.reshape(320,480)
            rays.append((mtx,P,low,cv2.dilate(low,np.ones((5,5),'B'))))
    ref=cKDTree(np.vstack(pts));assert ref.n==4486
    def affected(w):
        exact=np.zeros(len(w),bool);near=exact.copy();anyhit=exact.copy()
        for mt,P,low,region in rays:
            q=w@mt[:3,:3].T+mt[:3,3]/scale
            x,y=np.floor((q@P.T)[:,:2]/np.maximum(.1,q[:,2:3])).astype(int).T
            ids=np.flatnonzero((q[:,2]>.1)&(x>=0)&(x<480)&(y>=0)&(y<320))
            exact[ids]|=q[ids,2]<low[y[ids],x[ids]]
            near[ids]|=q[ids,2]<region[y[ids],x[ids]]
            anyhit[ids]|=low[y[ids],x[ids]]>0
        return dict(in_front=exact,within2px=near,any=anyhit,dist=ref.query(w,workers=1)[0])
    with tempfile.TemporaryDirectory(dir=G) as temp:
        I,road,_,_,names,labels,_=setup(stage,Path(temp))
        m,sp=I.m,I.sp
        prep,ll=I.logs(names)
        xyz_path=m.H/'world_support.npz';assert sha(xyz_path)==inp['world_sha']
        with np.load(xyz_path) as h:xyz=h['xyz'];raws=h['raws']
        groups=[];holes={}
        for i in m.FOUR+m.LATE:
            u,_,before,trial=[m.load(i,3,prep,[row]) for row in ll]
            obs,z,prior,v=road.witnesses()[i,3]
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
            def stage_score(q):
                alpha=q['delete_alpha'][y,x];dz=q['delete_z'][y,x]-z[y,x]
                valid=alpha>=.5
                return valid,valid&(abs(dz)<=sp.tol(z[y,x])),valid&(dz< -sp.tol(z[y,x])),valid&(dz>sp.tol(z[y,x])),dz
            v0,ok0,n0,f0,d0=stage_score(before)
            v1,ok1,n1,f1,d1=stage_score(trial)
            low0=(before['delete_alpha']<.1)&core
            low1=(trial['delete_alpha']<.1)&core
            holes[i]=dict(n=int(core.sum()),weak=[int(low0.sum()),int(low1.sum())],supported=[int((low0&obs).sum()),int((low1&obs).sum())],new=int((low1&~low0).sum()),restored=int((low0&~low1).sum()),new_support=int((low1&~low0&obs).sum()))
            groups.append(dict(raw=np.full(len(x),i),ok0=ok0,ok1=ok1,near0=n0,near1=n1,far0=f0,far1=f1,
                valid0=v0,valid1=v1,d0=d0,d1=d1,**affected(w)))
        a={k:np.hstack([g[k] for g in groups]) for k in groups[0]}
        def stats(mask):
            q=mask&a['valid0']&a['valid1']
            def both(key):return [int(a[key+str(k)][mask].sum()) for k in range(2)]
            def stat(fn):return [float(fn(a['d'+str(k)][q])) for k in range(2)] if q.any() else None
            return dict(n=int(mask.sum()),visible=both('valid'),covered_both=int(q.sum()),accurate=both('ok'),too_near=both('near'),too_far=both('far'),
                in_front=int(a['in_front'][mask].sum()),within2px=int(a['within2px'][mask].sum()),
                any=int(a['any'][mask].sum()),dist_lt25cm=int((a['dist'][mask]<=.25).sum()),median_distance_m=float(np.median(a['dist'][mask])) if mask.any() else None,
                mae=stat(lambda d:np.mean(abs(d))),signed_m=stat(np.mean))
        def analyze(mask):
            return {k:stats(mask&v) for k,v in dict(all=a['raw']>=0,lost=a['ok0']&~a['ok1'],gained=~a['ok0']&a['ok1'],kept=a['ok0']&a['ok1']).items()}
        results={'right':analyze(a['raw']<100),'late':analyze(a['raw']>=100)}
        base=read((LEGACY/'records' if check else A/'records'/stage)/'deletion.json')
        for label,parts in results.items():
            row=parts['all']
            refrow=base['summary'][label]
            arms=[names[2]]*2 if check else names[-2:]
            assert row['n']==refrow['supported'] and row['accurate']==[refrow['by_method'][j]['strong_supported'] for j in arms]
            if check:assert parts['lost']['n']==0
            print(label,row,parts['lost'])
        out=dict(code=sha(__file__),stage=stage,definition='Each right deletion reference is the actual nearest repeated static road return. Project it into all 58 original front training grids. Count if its centre falls ahead of the allowed band, at the trained pixel or inside a two-pixel radius in L-infinity. This can overcount relative to discrete bins and does not bound Gaussian footprints. Other contributors may matter. No test data used in fitting.',
           groups=results,holes=holes,raw={i:stats(a['raw']==i) for i in holes})
        save(A/'records'/('spill_check.json' if check else stage+'/spill.json'),out)
if __name__=='__main__':run(sys.argv[1])
