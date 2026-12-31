"""A second, sensor-only visibility audit. Keep the frozen centre-time score untouched."""
import os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scipy.spatial.transform import Rotation
from build_runtime import J,read,sha,HERE,save
import editgeo_support as u
import editgeo_blend as b
from editgeo_support import s,cv2,np,OUT,MASK,GRID
def column_box(data,v,sensor,track,idx,shift,mid=False):
    """Evaluate ray to moving box intersections at the original distorted sensor column."""
    raw=v['raw'];origin,R,K=s.camera(data,v)
    y,x=np.unravel_index(idx,GRID)
    d=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K).T
    xs,ys=d[:,:2].T
    k1,k2,p1,p2,k3=sensor['dist']
    r=xs**2+ys**2
    u=xs*(1+r*(k1+r*(k2+r*k3)))+2*p1*xs*ys+p2*(r+2*xs*xs)
    frac=1-(u*sensor['fx']+sensor['cx']+.5)/sensor['width']
    dt=sensor['wait']+sensor['duration']*np.clip(frac,0,1)
    if mid:dt*=0
    p,A,h,off=s.measured(data,raw,track)
    delta=(v['timestamp_s']-v['frame_timestamp_us']*1.e-6-off)+dt
    xyz=np.tile(p+shift,(len(d),1))
    orient=np.tile(A,(len(d),1,1));valid=np.abs(delta)<1e-10
    for sign in [-1,1]:
        j=raw+sign
        if not 0<=j<199 or track not in data['objects'][j]:continue
        q,B,_,off1=s.measured(data,j,track)
        period=(data['frames'][j]['timestamp_us']-v['frame_timestamp_us'])*1.e-6
        if abs(abs(period)-.1)>=.005 or abs(period+off1-off)<1e-6:continue
        a=delta/(period+off1-off)
        m=(a>=0)&(a<=1)
        if m.any():
            xyz[m]+=a[m,None]*(q-p)
            orient[m]=A@Rotation.from_rotvec(a[m,None]*Rotation.from_matrix(A.T@B).as_rotvec()).as_matrix()
            valid[m]=True
    offset=origin+(dt[:,None]*sensor['v'])@R.T-xyz
    direction=Rotation.from_rotvec(dt[:,None]*sensor['omega']).apply(d)@R.T
    o=np.einsum('ni,nij->nj',offset,orient)
    vec=np.einsum('ni,nij->nj',direction,orient)
    vec=np.where(np.abs(vec)<1.e-10,1.e-10,vec)
    a=(-h-o)/vec;c=(h-o)/vec
    near=np.minimum(a,c).max(1);far=np.maximum(a,c).min(1)
    return valid,(near>.1)&(far>=near),near,dt
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
    data=s.load_setup()
    sensors={(r['raw'],r['camera']):r for r in read(J/'rolling/rolling.json')['rows']}
    plan={x['actor']:x for x in data['plan']['requests']}
    jobs={t:{s.viewkey(r):r for r in read(OUT/t/'manifest.json')['rows']} for t in b.TAGS}
    results=[];test=0
    for r in read(MASK/'manifest.json')['rows']:
        k=s.viewkey(r);a,i,cam=k;v=data['views'][i,cam]
        assert sha(MASK/r['file'])==r['sha256']
        w=np.load(MASK/r['file'],allow_pickle=False)
        target=plan[a]
        args=(data,v,sensors[i,cam],target['track'])
        oldcore=w['core']
        if not oldcore.size:continue
        ok,hit,z,dt=column_box(*args,oldcore,np.zeros(3),True)
        if ok.all():
            assert hit.all()
            np.testing.assert_allclose(z,w['core_near'],atol=2e-4,rtol=1e-6)
            test+=len(z)
        center=np.zeros(GRID,'B');center.ravel()[oldcore]=1
        halo=np.flatnonzero(u.morph(center,5))
        srcok,source,_,_=column_box(*args,oldcore,np.zeros(3))
        for op in b.OPS:
            if not r['checks'][op]['synced']:continue
            shift=np.asarray(target['offsets_world_m'][op])
            valid,h,near,dt=column_box(*args,halo,shift)
            hull=np.zeros(GRID,'B');hull.flat[halo]=h|~valid
            unoccupied=~u.morph(hull,5).ravel()[oldcore]
            corrected=oldcore[srcok&source&unoccupied]
            fixed=w[op+'_old']
            vals=np.searchsorted(halo,fixed)
            assert np.array_equal(halo[vals],fixed)
            certified=np.intersect1d(fixed,corrected)
            front=w[op+'_blocked']
            if len(front):
                ids,cover,z,_=column_box(*args,front,shift)
                _,_,depth,_=s.sensor(data,(i,cam))
                path=s.LASER/f'{i:03}_{s.CAMS.index(cam)}.npz'
                assert sha(path)==data['laser'][path.name]
                with np.load(path,allow_pickle=False) as packet:
                    mask=packet['ev_track']!=target['ours_owner']
                    depth=np.where(depth>0,depth,np.inf)
                    np.minimum.at(depth,(packet['ev_y'][mask],packet['ev_x'][mask]),packet['ev_z'][mask])
                ahead=front[ids&cover&(depth.ravel()[front]<z-.35)]
            else:ahead=front
            entry=dict(actor=a,raw=i,camera=cam,op=op,old=len(fixed),inside_shifted=int((valid[vals]&h[vals]).sum()),
                ms=float(dt[vals].mean()*1000) if len(vals) else None,models={})
            for t,docs in jobs.items():
                owner=b.layers(OUT/t,b.relative(r),docs[k],op)[0].ravel()
                entry['models'][t]={n:[int((owner[p]>=.5).sum()),len(p)] for n,p in dict(original=fixed,confirmed=certified,
                        revised=corrected,foreground=front,confirmed_front=ahead).items()}
            results.append(entry)
    assert test>100000
    def reduce(t,op,region):
        rows=[(r['actor'],*r['models'][t][region]) for r in results if r['op']==op and r['models'][t][region][1]>=8]
        groups={}
        for a,n,total in rows:groups.setdefault(a,[]).append(100*n/total)
        by={a:float(np.mean(v)) for a,v in groups.items()}
        return dict(vehicles=len(by),views=len(rows),hits=sum(x[1] for x in rows),pixels=sum(x[2] for x in rows),by_actor=by,equal=float(np.mean(list(by.values()))) if by else None)
    doc=dict(test_rays=test,source=sha(MASK/'manifest.json'),code=sha(__file__),
        per_op={op:{n:{t:reduce(t,op,n) for t in b.TAGS} for n in ('original','confirmed','revised','foreground','confirmed_front')} for op in b.OPS},
        flags=[r for r in results if any(m[n][0] for m in r['models'].values() for n in ('original','revised'))],
        definitions='Original: centre camera box with a 2 pixel margin. Confirmed: intersection with per-ray source core and per-column vacated region. Revised: same source core also intersected at column time, no translated intersection in its 5x5 window. Confirmed front: original rays with nearer returns still in front at their own exposure. Reject unsupported times. Use >=8 pixels and equal vehicle weights.')
    paired=read(OUT/'paired.json')['metrics']
    for op in b.OPS:
        for t in b.TAGS:
            for key,name in [('original','old_owner_pct'),('foreground','foreground_overwritten_pct')]:
                y=doc['per_op'][op][key][t]
                assert abs(y['equal']-paired[op+'_'+name]['equal_actors'][t])<1.e-6
                print(op,t,key,y['equal'])
    file=HERE/'edit_readout.json'
    if '--verify' in sys.argv:assert doc==read(file)
    else:save(file,doc)
    print('PASS',test,len(doc['flags']))
if __name__=='__main__':main()
