"""Counterpart statistics on identical held road and car samples."""
from four import *
def n(x):return int(x.sum())
def run():
    prep,logs=viewsets()
    old=m.read(REC/'four.json')
    out={}
    for group,times,cams in [('four',m.FOUR,[1,3]),('late',m.LATE,[3])]:
        hits=[];car=[]
        for i in times:
            macro=[]
            for k in cams:
                pair=[m.load(i,k,prep,[x]) for x in logs]
                d=pair[0]
                x,y,z,owner,beam=d['rays'].T
                x=x.astype(int);y=y.astype(int)
                mask=d['added'][y,x]&(owner==0)
                v,u,zz=y[mask],x[mask],z[mask]
                tol=.15+.025*zz
                hits.append(np.stack([np.stack([a['front_lower'][mask]>=.5,
                    (a['static_z'][v,u]<zz-tol)&(a['static_alpha'][v,u]>=.1),
                    abs(a['depth'][v,u]-zz)<=tol,abs(a['static_z'][v,u]-zz)<=tol,
                    a['a3'][v,u]<.1,abs(a['depth'][v,u]-zz),abs(a['static_z'][v,u]-zz)]) for a in pair]))
                if group=='four':
                    u,v,z,beam=d['common'].T
                    u=u.astype(int);v=v.astype(int)
                    macro.append(np.stack([np.stack([a['a3'][v,u],(a['a3z'][v,u]-z)/(.15+.025*z)]) for a in pair]))
            if macro:car.append(np.stack(macro))
        q=np.concatenate(hits,axis=-1)
        strong=q[:,0].astype(bool)
        freed=strong[0]&~strong[1]
        assert [n(s) for s in strong]==[old['summary'][t][group]['strong'] for t in ['road','visibility']]
        row=dict(n=len(freed),fixed=n(freed),new=n(~strong[0]&strong[1]),persistent=n(strong.all(0)),freed_by_method={})
        for j,method in enumerate(['road','visibility']):
            a=q[j][:,freed]
            row['freed_by_method'][method]=dict(near_static=int(a[1].sum()),good_depth=int(a[2].sum()),
                static_close=int(a[3].sum()),a3_below_10pct=int(a[4].sum()),composite_mae=float(a[5].mean()),static_mae=float(a[6].mean()))
        if car:
            c=np.concatenate(car,axis=-1)
            ok=(c[:,:,0]>=.5).all(0)
            good=(abs(c[:,:,1])<=1).all(0)&ok
            assert [n(g) for g in good]==[522,old['matched']['visibility']['close_both']]
            same=ok.all(0)
            lost=good[0]&~good[1]
            row['depth']=dict(lost=n(lost),gained=n(~good[0]&good[1]),
              disappeared=n(lost&~ok[1]),fail_front=n(lost&(abs(c[0,1,1])>1)),fail_right=n(lost&(abs(c[1,1,1])>1)),
              farther_right=n(lost&(c[1,1,1]>1)),same=n(same),
              sensitivity={str(x):[n((np.abs(c[:,j,1])<=x).all(0)&same) for j in range(2)] for x in [.8,1,1.2,1.5,2.]})
        out[group]=row
    m.save(REC/'tradeoff.json',dict(summary=out,checkpoints=old['checkpoints'],source=m.sha(Path(__file__))))
    print(out)
if __name__=='__main__':run()
