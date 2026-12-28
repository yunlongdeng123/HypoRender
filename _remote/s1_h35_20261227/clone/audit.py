"""Initialization-only road screens. H15 labels are attached only after forming sets."""
from initial import *
def select():
    z=np.load(O/'seeds.npz')
    s=np.load(O/'returns.npz')
    ii=s['idx']
    d={k:z[k][ii] for k in z.files}
    raw=d['raw']
    valid=np.abs(np.array(train)[:,None]-raw[None,:])>=5
    Z=s['xy']
    delta=d['delta']
    deeper=valid&(Z>=.2)&(np.abs(Z-delta)<=.1)
    lower=valid&(Z>=.2)
    hit=s['hit']&valid
    weak=s['weak']&valid
    col=s['col']&valid
    org=s['org']
    p=q=np.zeros(len(ii))
    base=np.zeros(len(ii))
    hitbase=np.zeros(len(ii))
    for m,f in [(deeper,base),(hit,hitbase)]:
        first=m.argmax(axis=0)
        last=len(train)-1-m[::-1].argmax(axis=0)
        f[:]=np.where(m.any(0),np.linalg.norm(org[first]-org[last],axis=1),0)
    d.update(near=hit.sum(0),near15=weak.sum(0),col=col.sum(0),under=deeper.sum(0),lower=lower.sum(0),base=base,hitbase=hitbase,
             total=(np.isfinite(Z)&valid).sum(0))
    return d
def flags(d):
    v=d.__getitem__
    plate=v('count')>=3
    wide=v('sigma')>.2
    high=v('delta')>.25
    core=v('road_core')&plate
    pole=v('pole')
    support=(v('near')>=2)&(v('hitbase')>=.5)
    strong=(v('under')>=3)&(v('base')>=1)
    zero=v('near15')==0
    geom=plate&wide&high
    loose=geom&v('road_core')&~pole
    strongrule=loose&strong&zero
    review=loose&strong&~support
    return dict(road_9x9=core,road_9x9_abs10cm=core&(abs(v('delta'))<.10),road_9x9_supported=core&support,
                wide=core&wide,high=core&high,high_and_wide=core&geom,loose=loose,
                loose_support=loose&support,loose_zero=loose&zero,loose_strong=loose&strong,review=review,
                strongrule=strongrule,pole_sign_light=pole,strict_pole=v('sem')==5,pole_before_semantics=pole&geom,
                pole_before_semantics_strong=pole&geom&strong&zero,strict_pole_before_semantics=(v('sem')==5)&geom,
                pole_loose=pole&loose,pole_review=pole&review)
def counts(d):
    ids=d['ids']
    out={}
    for step in ('D02','D05','D10','H14','H15'):
        with np.load(J/(step+'.npz')) as z:
            lineage=z['lineage'].astype(int).ravel()
            out[step]=np.bincount(lineage,minlength=ids.max()+1)[ids]
    return out
def detail(d,c,i):
    fields=('ids','raw','sem','road_core','pole','sigma','delta','count','nearest','optical','near','near15','col','under','lower','total','base','hitbase')
    def clean(x):
        return (None if not np.isfinite(x) else round(float(x),5)) if x.dtype.kind=='f' else x.item()
    return {**{k:clean(d[k][i]) for k in fields},'survivors':{k:int(x[i]) for k,x in c.items()}}
def metrics(mask,c):
    f=c['H15'][mask]
    N=len(f)
    return dict(n=N,alive=int((f>0).sum()),h15_ge10=int((f>=10).sum()),h15_ge100=int((f>=100).sum()),h15_ge1000=int((f>=1000).sum()),h15_max=int(f.max(initial=0)),
                survivor_sums={k:int(x[mask].sum()) for k,x in c.items()})
def main():
    d=select()
    g=flags(d)
    c=counts(d)
    key=d['ids']==394304
    assert key.sum()==1
    k=key.argmax()
    print('seed',detail(d,c,k))
    out=dict(frame_gap_raw=5,ntrain=len(train),n_road_or_poles=len(d['raw']),screening_note='Diagnostic thresholds chosen retrospectively. Counts = all surviving Gaussians sharing an original seed. No output used to compute screen. No parent links. No model changes.',target=detail(d,c,k),groups={},other_sources={},target_in=[],top_road=[])
    for name,m in g.items():
        if m[k]:out['target_in'].append(name)
        out['groups'][name]=metrics(m,c)
        out['other_sources'][name]=metrics(m&~key,c)
        x=out['groups'][name]
        print(name,int(m[k]),x['n'],x['h15_ge100'],x['h15_ge1000'],x['survivor_sums']['H15'])
    for i in np.argsort(-c['H15']*g['road_9x9'])[:20]:
        out['top_road'].append(detail(d,c,i))
    save(ROOT/'summary.json',out)
if __name__=='__main__':main()
