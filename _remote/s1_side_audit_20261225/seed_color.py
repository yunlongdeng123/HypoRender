"""Cross-time color predictability at ordinary initial centers. No model mutation."""
from sampling import *
B=op.B
def observations(world,v):
    T=np.array(v['T_source_world_from_camera'])
    xyz=world@T[:3,:3]-T[:3,3]@T[:3,:3]
    K=np.array(v['K'])
    proj=xyz@K.T
    z=proj[:,2]
    j=np.flatnonzero((z>.5)&(z<80)&(proj[:,0]>0)&(proj[:,0]<480*z)&(proj[:,1]>0)&(proj[:,1]<320*z))
    xy=proj[j,:2]/z[j,None]
    x,y=np.floor(xy).astype(int).T
    lab,sta,car,s=masks(v)
    sta=cv2.erode(sta.astype('B'),np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    dep=np.load(io.BytesIO(g.check(v['depth'],v['input_sha256']['depth'])))['depth']
    # Pick nearest projected center before testing depth agreement.
    a=y*480+x
    order=np.lexsort((z[j],a))
    hit=order[np.r_[True,np.diff(a[order])!=0]]
    good=sta[y,x]&(dep[y,x]>0)&(np.abs(z[j]-dep[y,x])<np.maximum(.3,.01*z[j]))
    k=hit[good[hit]]
    vals=rgb(v)[y[k],x[k],::-1]
    return j[k],vals, int(np.count_nonzero(sta&(dep>0)))
def main():
    report=read(B/'checks/native_selection.json')
    path=B/'checks/native_capture_mask.npz'
    assert sha(path)==report['native_mask_sha256']
    with np.load(path) as z:
        points=z['xyz_model'][~z['remove']][:report['ordinary_after']]
    assert len(points)==427152
    M=np.loadtxt(B/'inputs/transform_matrix.txt')
    world=(points-M[:3,3])@np.linalg.inv(M[:3,:3]).T
    groups={}; data={}
    for key in [2,3]:
        name=g.CAM[key]
        count=np.zeros(len(world),int)
        sums=np.zeros((len(world),3)); squares=np.zeros_like(sums)
        total=0;hits=0
        for i in range(199):
            if i%5==4:continue
            j,v,n=observations(world,g.V[i,name])
            total+=n;hits+=len(j)
            count[j]+=1
            sums[j]+=v
            squares[j]+=v.astype('d')**2
        mean=sums/count.clip(min=1)[:,None]
        std=np.sqrt(np.maximum(0,squares/count.clip(min=1)[:,None]-mean**2))
        good=(count>=2)&(std.max(1)<=51)
        prior=sums.sum(0)/count.sum()
        rows=[]
        for i in HELD:
            j,v,n=observations(world,g.V[i,name])
            q=good[j]
            assert q.any()
            # Metric is point-wise, no splat size, opacity or compositing.
            a=v[q].astype(float)
            e=np.stack([abs(a-m).mean() for m in (0,prior,mean[j[q]])])
            rows.append(dict(raw=i,positive=n,matched=len(j),touched=int(q.sum()),mae=e.tolist()))
        result=dict(train_support=total,train_hits=hits,first=int((count>0).sum()),twice=int((count>=2).sum()),stable=int(good.sum()),mean_rgb=prior.tolist())
        for group,seq in [('held',rows),('early',rows[:20]),('late',rows[20:])]:
            vals=np.array([r['mae'] for r in seq])
            result[group]=dict(n=len(seq),mae=vals.mean(0).tolist(),ci_vs_mean=m.interval(seq,vals[:,2]-vals[:,1]),better_than_mean=int((vals[:,2]<vals[:,1]).sum()),
               **{k:sum(r[k] for r in seq) for k in ['positive','matched','touched']})
        groups[name]=result
        data[key]=good
        print(key,result,flush=True)
    save(HERE/'records/seed.json',dict(source=sha(Path(__file__)),mask=sha(path),ordinary=len(world),overlap=int((data[2]&data[3]).sum()),groups=groups,
       procedure='Separate camera priors. Old K-.5 nearest pixel. Ordinary seed nearest within pixel, static eroded radius2, optical depth within max(.30m,1%). At least 2 training times and maximum per-channel std <=51. Predict held colors at supported seed centers only, no renderer. Frame-mean MAE columns black, single training camera mean, training seed mean. 10-raw block paired CI of seed minus camera mean. No updates.'))
if __name__=='__main__':main()
