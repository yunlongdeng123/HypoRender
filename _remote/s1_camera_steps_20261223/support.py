"""Right camera training support at fixed LiDAR common points. No held-out colors."""
from score import *
from isolate import B
idx=read(m.Z/'motion/index.json')
actors=read(B/'config_C.json')['dynamic_actor_ids']
reverse={v:k for k,v in m.aliases.items()}
rows=[]
for i in range(199):
    if i%5==4:continue
    with np.load(io.BytesIO(m.check(m.Z/f'motion/{i:03d}.npz',idx['rows'][i]['sha256']))) as pack:
        p=pack['FR'].copy()
    if not len(p):continue
    v=geom.V[i,m.CAM[3]]
    labels=geom.support(v,'instance')
    sem=geom.support(v,'semantic')
    good=geom.support(v,'valid')>0
    dyn=np.isin(labels,actors)&np.isin(sem,np.arange(13,19))&good
    for key in ['a7','a19']:
        a=reverse[key]
        q=p[p[:,4]==a,2:4]
        if len(q)<30:continue
        x,y=np.rint((q+[.5,38.5])*[480/832,320/555]-.5).astype(int).T
        target=dyn&(labels==a)
        n=int(np.count_nonzero(target))
        rows.append(dict(raw=i,vehicle=key,n=len(q),xmin=int(min(x)),xmedian=float(np.median(x)),xmax=int(max(x)),
            mask_px=n,valid=float(good[y,x].mean()),box=float((labels[y,x]==a).mean()),
            semantic=float(np.isin(sem[y,x],np.arange(13,19)).mean()),target=float(target[y,x].mean())))
out={}
for key in ['a7','a19']:
    group=[r for r in rows if r['vehicle']==key]
    out[key]=dict(train_units=len(group),n=sum(r['n'] for r in group),raw=[group[0]['raw'],group[-1]['raw']],
        **{k:float(np.mean([r[k] for r in group])) for k in ['xmedian','valid','box','semantic','target','mask_px']})
print(out)
save(A/'records/support.json',dict(aggregate=out,rows=rows,source=sha(B/'base_code/front3_data.py'),split='raw % 5 != 4'))
