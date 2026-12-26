"""Only additional rule: veto any split which touches a measured co-visible a3 return.
Use only the fit subset to make decisions. Keep 40 training times for validation.
"""
from fit import *
motion=W/'scene065_consistency_20261221/motion'
assert sha(motion/'index.json')=='f96e8ad24707aa235c7d98c477b20a4c50347eae0b0ba2aaf52e27f800e7d4eb'
rows=read(motion/'index.json')['rows']
def common(i):
    assert i in FIT or i in CHECK
    p=motion/f'{i:03}.npz'
    assert rows[i]['raw']==i and rows[i]['sha256']==sha(p)
    a=np.load(p)['FR'];a=a[a[:,4]==4]
    uv=np.floor((a[:,:4].reshape(-1,2,2)+[.5,38.5])/[832/480,555/320]).astype(int)
    return uv
def cloud():
    assert sha(D/'plan.npz')==read(REC/'fit.json')['plan']
    with np.load(D/'plan.npz') as raw:p=dict(raw)
    idx=np.searchsorted(f.a['ids'],p['parent'])
    assert (p['parent']==f.a['ids'][idx]).all()
    xyz=np.column_stack([p['parent_xyz'],p['xyz'].reshape(-1,6)]).reshape(-1,3)
    sig=np.column_stack([p['parent_sigma'],p['sigma'].reshape(-1,6)]).reshape(-1,3)
    base=np.repeat(f.Q[idx],3,axis=0)*sig[:,None,:]/f.scale
    opacity=np.column_stack([p['parent_opacity'],p['opacity']]).reshape(-1)
    return p,xyz,base,opacity
def support(i,xyz,base,opacity):
    uv=common(i)
    affected=np.zeros(len(xyz)//3,bool)
    if len(uv):
        for j,k in enumerate([1,3]):
            mask=np.zeros((320,480),'B')
            x,y=uv[:,j].T
            mask[y,x]=1
            # Same 3x3 neighbourhood as the visibility filter. Count every active
            # projected footprint, without depth ordering or image-based ranking.
            y,x=np.where(cv2.dilate(mask,np.ones((3,3),'B')))
            mat,_=project(i,k,xyz,base)
            test=thickness(mat,opacity,(y,x,np.full(len(y),1.e6)))
            affected|=test.reshape(-1,3).sum(1)>0
    return len(uv),affected
def run():
    p,xyz,base,opacity=cloud()
    active=np.zeros(len(p['parent']),int)
    train_count=0
    for i in FIT:
        m,flag=support(i,xyz,base,opacity)
        active+=flag
        train_count+=m
    keep=active==0
    plan=D/'guarded.npz'
    assert not plan.exists()
    np.savez(plan,**{k:v[keep] for k,v in p.items()})
    save(REC/'guard.json',dict(source=sha(Path(__file__)),rays=sha(motion/'index.json'),plan=sha(plan),
          original=sha(D/'plan.npz'),before=len(keep),chosen=int(keep.sum()),train_pairs=train_count,fit=FIT))
    print(train_count,len(keep),int(keep.sum()),flush=True)
    result=[]
    for group,times in [('fit',FIT),('check',CHECK)]:
        w=np.zeros(3);points=0;other=0;tested=0
        for i in times:
            pix=road(i)
            if group=='check':
                c,q=support(i,xyz,base,opacity)
                tested+=c
                other+=int(q[keep].sum())
            if len(pix[0]):
                mat,_=project(i,3,xyz,base)
                t=thickness(mat,opacity,pix).reshape(-1,3)
                w+=[t[:,0].sum(),t[:,1:].sum(),t[keep,1:].sum()+t[~keep,0].sum()]
                points+=len(pix[0])
        row=dict(group=group,road_rays=points,thickness=w.tolist(),count_check_pairs=tested,remaining_contacts=other)
        print(row)
        result.append(row)
    save(REC/'guard_check.json',dict(plan=sha(plan),validation=result))
if __name__=='__main__':run()
