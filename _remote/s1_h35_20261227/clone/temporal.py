"""Per-frame apparent world-height offsets on fixed XY neighborhoods.
Positive dz = seed higher. Time differences measured relative to PLY capture.
"""
from audit import *
def trend():
    d=select()
    c=counts(d)
    g=flags(d)
    s=np.load(O/'returns.npz')
    Z=s['xy']
    dt=np.array(train)[:,None]-d['raw'][None,:]
    tgt=np.where(d['ids']==394304)[0][0]
    trace=[]
    for i,f in enumerate(train):
        if np.isfinite(Z[i,tgt]) or s['weak'][i,tgt]:
            trace.append({'raw':f,'dz':round(float(Z[i,tgt]),4) if np.isfinite(Z[i,tgt]) else None,'near12':bool(s['hit'][i,tgt]),'near15':bool(s['weak'][i,tgt])})
    groups={'clean_core':g['road_9x9']&~d['pole'],'abs10cm':g['road_9x9_abs10cm'],'highwide':g['loose'],'strict_pole':g['strict_pole']}
    out={'trace':trace,'by_raw_delta':{},'temporal_slope':{}}
    for name,m in groups.items():
        rec=[]
        x=dt[:,m];y=Z[:,m]
        for a,b in [(-60,-40),(-40,-30),(-30,-20),(-20,-10),(-10,-5),(-5,0),(0,1),(1,5),(5,10),(10,20),(20,30),(30,40),(40,60)]:
            ix=(x>=a)&(x<b)&np.isfinite(y)
            if np.any(ix):
                rec.append(dict(begin=a,end_excl=b,n_seeds=int(ix.any(0).sum()),n=int(ix.sum()),q10_50_90_m=np.quantile(y[ix],[.1,.5,.9]).round(4).tolist()))
        out['by_raw_delta'][name]=rec
    use=(abs(dt)<=50)&np.isfinite(Z)
    x=np.where(use,dt,0).astype('f')
    y=np.where(use,Z,0)
    num=use.sum(0)
    xx=(num*(x*x).sum(0)-x.sum(0)**2)
    xy=(num*(x*y).sum(0)-x.sum(0)*y.sum(0))
    yy=(num*(y*y).sum(0)-y.sum(0)**2)
    slope=np.divide(xy,xx,out=np.zeros_like(xy),where=xx>0)*10
    rho=np.divide(xy,np.sqrt(np.maximum(xx*yy,0)),out=np.zeros_like(xy),where=(xx*yy)>0)
    usefit=(num>=5)&((np.where(use,dt,-1000).max(0)-np.where(use,dt,1000).min(0))>=15)
    for name,m in groups.items():
        k=m&usefit
        out['temporal_slope'][name]=dict(n=int(k.sum()),median_m_per_sec=round(float(np.median(slope[k])),5) if np.any(k) else None,rising=int((k&(rho>.85)&(slope>.05)).sum()),falling=int((k&(rho<-.85)&(slope<-.05)).sum()))
    out['target_slope']=[round(float(slope[tgt]),5),round(float(rho[tgt]),5),int(num[tgt])]
    print(trace, out['target_slope'],out['temporal_slope'])
    print(out['by_raw_delta']['clean_core'])
    save(ROOT/'temporal.json',out)
if __name__=='__main__':trend()
