"""Non-overlapping 30-time replication, with a frozen generator and no Gaussian model.
Setting: training evidence only, at least two source timestamps separated by 5.
Compare minimum and median under the same pixel convention, first return and masks.
"""
import sys,io
from pathlib import Path
K=Path(__file__).resolve().parent
sys.path.insert(0,str(K.parent/'s1_side_audit_20261225'))
import sampling as source
from pixel import m,np,count,targets,s
g=source.g
cv2=g.cv2
hold=[i for i in range(4,199,5) if i not in m.FOUR+m.LATE]
pin='9db2c812ba0e99bcdcce9ae8a2c4c2030c5b3be2788b095ed0efde86f927e2e5'
assert m.sha(K/'pixel.py')==pin and len(hold)==30
def gather(i,k,f,c,xyz,cp,t,vel,owner):
    v=g.V[i,m.CAM[k]]
    assert not v['train']
    u,x,y,z,_=source.pre_mask(i,f,c,xyz,cp,t,vel)
    pix=y*480+x
    idx=np.lexsort((z,pix))
    idx=idx[np.r_[True,np.diff(pix[idx])!=0]]
    pix=pix[idx]
    valid=g.support(v,'valid')>0
    sem=g.support(v,'semantic')
    o=g.support(v,'instance')
    dep=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
    road=valid&(sem==0)
    inner=cv2.erode(road.astype('B'),np.ones((11,11),'B'),borderValue=0,borderType=0)>0
    k5=np.ones((5,5),'B')
    vehicles=np.zeros_like(o,'B');dyn=owner[u]!=0
    vehicles[y[dyn],x[dyn]]=1
    safe=inner&(cv2.dilate(vehicles,k5)==0)
    added=safe&(o==4)&(cv2.dilate(((dep>.5)&(dep<80)&road).astype('B'),k5)>0)
    ordinary=safe&(o==0)
    car=cv2.erode(((o==4)&np.isin(sem,range(13,19))&valid).astype('B'),k5)>0
    def at(q):return q.ravel()[pix]
    return pix,z[idx],dict(a3=at(added)&(owner[u[idx]]==0),ordinary=at(ordinary)&(owner[u[idx]]==0),
            vehicle=at(car)&(owner[u[idx]]==4))
def score(q):
    z,t,h=q
    shared=(t>0)&(h>0)
    result=dict(n=len(z),joint=count(shared))
    for mode,val in [('min',t),('median',h)]:
        a=val>0
        e=val-z;ok=abs(e)<=s.tol(z)
        result[mode]=dict(n=count(a),good=count(a&ok),joint_good=count(shared&ok),
            near=count(a&(e < -s.tol(z))),far=count(a&(e>s.tol(z))),
            mae=m.summary(abs(e[a])),joint_mae=m.summary(abs(e[shared])))
    return result
def aggregate(items,key):
    data=[r[key] for r in items]
    arr=np.concatenate(data,axis=1)
    if key=='vehicle':
        z,t,h=arr
        return dict(n=len(z),**{name:dict(observed=count(v>0),too_near=count((v>0)&(v<z-s.tol(z))),
            behind=count(v>z+s.tol(z))) for name,v in [('min',t),('median',h)]})
    o=score(arr);rows=[]
    for raw in sorted({r['raw'] for r in items}):
        q=score(np.concatenate([r[key] for r in items if r['raw']==raw],axis=1))
        if q['joint']:rows.append([q[n]['joint_mae']['mean'] for n in ['min','median']])
    if rows:
        a=np.asarray(rows)
        o.update(times=len(rows),improved_times=count(a[:,1]<a[:,0]),per_time_mean=a.mean(0).tolist())
    return o
def run():
    path=m.H/'world_support.npz'
    cache=m.read(K/'records/witness.json')
    assert m.sha(path)==cache['cloud']
    with np.load(path,allow_pickle=False) as d:cloud,frames=d['xyz'],d['raws']
    assert set(np.unique(frames))==set(i for i in range(199) if i%5!=4)
    assert m.sha(Path(source.__file__))=='74425456fdf7e60e6f71eb46a22d0bee6a37111cee120c41213da6ad30f4c27d'
    assert m.sha(Path(g.__file__))=='81b235429bf73e04cfbed89c0a15d91a208c5e9be436278b991c37491aab77cf'
    rows=[]
    for i,f in source.op.records(*source.op.SOURCES['065']):
        if i not in hold:continue
        xyz,cp,_,t=g.returns(f,False);owner,vel=g.moving(f,xyz)
        for c in f.context.camera_calibrations:
            k=c.name
            if k not in m.CAM:continue
            v=g.V[i,m.CAM[k]]
            mn,md=targets(cloud,frames,i,v,0.)
            pix,z,masks=gather(i,k,f,c,xyz,cp,t,vel,owner)
            q=np.stack((z,mn.ravel()[pix],md.ravel()[pix]))
            assert np.isfinite(q).all()
            rows.append(dict(raw=i,k=k,**{n:q[:,a] for n,a in masks.items()}))
        print(i,len(rows),flush=True)
    assert len(rows)==90 and {(r['raw'],r['k']) for r in rows}=={(i,k) for i in hold for k in m.CAM}
    output=dict(source=m.sha(Path(__file__)),algorithm=pin,cloud=cache['cloud'],raws=hold,
        previous_times=m.FOUR+m.LATE,gpu_updates=0,views=[])
    for label,kk in [('all',[1,2,3]),('front',[1]),('left',[2]),('right',[3])]:
        items=[r for r in rows if r['k'] in kk]
        output[label]={n:aggregate(items,n) for n in ['a3','ordinary','vehicle']}
    for r in rows:
        output['views'].append(dict(raw=r['raw'],k=r['k'],**{n:score(r[n]) for n in ('a3','ordinary')}))
    m.save(K/'records/replicate.json',output)
    print(output['all'],flush=True)
if __name__=='__main__':run()
