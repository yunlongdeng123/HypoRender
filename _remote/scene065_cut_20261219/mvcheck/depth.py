"""Validate RGB on reciprocal depth correspondences. Depth/owner stay on the server."""
from check import *
import sys

def sample(img,uv,near=False):
    # cv2.remap stores image extents in signed shorts.
    shape=(0,)+img.shape[2:]
    if not len(uv):return np.empty(shape,'f')
    interp=cv2.INTER_NEAREST if near else cv2.INTER_LINEAR
    arr=img.astype('f')
    return np.concatenate([cv2.remap(arr,uv[i:i+30000,None].astype('f'),None,interp)[:,0]
                           for i in range(0,len(uv),30000)])

def rays(v,uv,z):
    q=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(v['K']).T
    return (q*z[:,None])@v['T'][:3,:3].T+v['T'][:3,3]

def check_pair(a,b):
    # Pixels are centres in both K matrices. Static rays only. Do not search
    # displacement that minimizes colour error. Exclude unreliable mixtures.
    yy,xx=np.nonzero((a['depth']>2)&(a['depth']<70))
    uv=np.column_stack([xx,yy])
    p=rays(a,uv,a['depth'][yy,xx])
    pix,z=projection(b,p)
    ok=(z>2)&(pix[:,0]>=1)&(pix[:,0]<B-2)&(pix[:,1]>=1)&(pix[:,1]<H-2)
    uv,pix,z=uv[ok],pix[ok],z[ok]
    mapped=sample(b['depth'],pix)
    back,bz=projection(a,rays(b,pix,mapped))
    err=np.linalg.norm(back-uv,axis=1)
    depth_ok=(np.abs(mapped-z)<.15+.04*z)&(err<1.0)&(bz>0)
    tag=sample(a['owner'],uv,True)
    owner_ok=tag==sample(b['owner'],pix,True)
    static=(tag==0)&(sample(a['dynamic'],uv)<.01)&(sample(b['dynamic'],pix)<.01)
    valid=owner_ok&depth_ok&static
    axy,bxy=uv[valid],pix[valid]
    mae=np.stack([np.abs(sample(a[k],axy)-sample(b[k],bxy)).mean(1) for k in ('base','image','fixed')],axis=1)
    return dict(proposed=len(uv),consistent_depth=int(depth_ok.sum()),owner_accepted=int((owner_ok&depth_ok).sum()),
                co_visible_a17=int((owner_ok&depth_ok&(tag==18)).sum()),co_visible_other_dynamic=int((owner_ok&depth_ok&(tag>0)&(tag!=18)).sum()),
                roundtrip_p95_px=rnd(np.percentile(err[valid],95)) if valid.any() else None,static=stats(mae))

def measure(i,extra=None):
    meta,row=load('diff115',i,extra)
    vs=meta['views']
    for cam,v in vs.items():
        d=J/'fullq/masks'/f'raw{i:03}'/(cam+'.npz')
        with np.load(d,allow_pickle=False) as p:
            for k in ['owner','depth']:
                v[k]=p[k]
                assert sha(v[k].tobytes())==v[k+'_sha256']
            assert sha(p['rgb'].tobytes())==v['native_rgb_sha256']
            v['dynamic']=p['dynamic']
        assert (v['owner']==18).sum()==v['owner_px']['a17']
    for cam,v in vs.items():
        peers=SIDE if cam==FR else [FR]
        v['fixed'],_=refine(v,[vs[k] for k in peers])
        assert np.array_equal(v['fixed'][v['owner']>0],v['image'][v['owner']>0])
    out={k:check_pair(vs[FR],vs[k]) for k in SIDE}
    return dict(raw=i,actual_input=not extra,recam_in_policy=not extra and 'diffused_front' in row['uniad'],
                state=row['state'],pairs=out)

def combined(rows):
    m=[r['pairs'][c]['static'] for r in rows for c in SIDE]
    m=[t for t in m if t['n']>0]
    n=sum(t['n'] for t in m)
    if not n:return dict(n=0,pairs=0)
    return dict(n=n,pairs=len(m),reduced=sum(t['after']<t['before'] for t in m),
                **{key:rnd(sum(t[key]*t['n'] for t in m)/n) for key in ('base','before','after')})

if __name__=='__main__':
    rs=[measure(i) for i in (45,60,75,95)]
    s=combined([r for r in rs if r['recam_in_policy']])
    print(s)
    out=dict(script=sha(Path(__file__).read_bytes()),core=sha((M/'check.py').read_bytes()),
             depth_method='35K camera z. Require absolute depth disagreement <0.15m + 4%, cycle <1px, matched static owner, dynamic contribution <0.01 on both sides.',
             units='8-bit mean absolute pixel error',rows=rs,summary_recam_only=s)
    save(M/'depth_v2.json',out)
