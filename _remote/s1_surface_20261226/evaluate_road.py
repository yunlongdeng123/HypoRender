"""Evaluate the fixed road cohorts and isolate occupancy at depth, separately from mean depth."""
from mass import *
M=A.parent/'s1_median_seam_20261226'
sys.path.insert(0,str(M))
import four as f, support_pair as sp
from four import m
import cv2
J=W/'s1_road_fov_20261225'/'road'
V=W/M.name/'road'
JOB=dict(A=J,B=V,**{j:G/j for j in 'CDE'})
REC=A/'records'
def evidence(k):
    f.R=sp.R=JOB[k]
    f.REC=sp.REC=G/k/'analysis'
    f.REC.mkdir(exist_ok=True,parents=True)
    if k!='A':
        f.check()
        sp.run(False)
    return f.viewsets()
def logs(names):
    found=[]
    for k in names:
        f.R=JOB['B' if k=='A' else k]
        prep,pair=f.viewsets()
        found.append(pair[0 if k=='A' else 1])
    assert len({t['checkpoint'] for t in found})==len(names)
    return prep,found
def data(names,probe):
    prep,alllogs=logs(names)
    rows={}; vehicle=[]
    for i,key,c,x,y,z,inside in paths():
        k=int(key[-1])
        d=[m.load(i,k,prep,[p]) for p in alllogs]
        cat=('front' if k==1 else 'right') if i in m.FOUR else 'late'
        if i in m.FOUR:
            u,v,t,beam=d[0]['common'].T
            u=u.astype(int);v=v.astype(int)
            a=np.stack([q['a3'][v,u] for q in d])
            dz=np.stack([q['a3z'][v,u]-t for q in d])
            assert all(np.array_equal(d[0]['common'],q['common']) for q in d)
            if k==1:prev=(i,beam,a,dz,t)
            else:
                assert prev[0]==i and np.array_equal(prev[1],beam)
                vehicle.append((i,prev[2],a,prev[3],dz,prev[4],t))
        a=np.stack([q['static_alpha'][y,x] for q in d])
        dz=np.stack([q['static_z'][y,x]-z for q in d])
        log=dict(alpha=a,error=dz)
        if probe:
            allmass=[]
            for j,name in enumerate(names):
                root=G/name/'mass'
                p=root/(key+'.npz')
                check=read(root/'receipt.json')
                assert sha(p)==check['rows'][key]['sha'] and check['checkpoint']==alllogs[j]['checkpoint']
                assert check['source']==sha(A/'mass.py')
                with np.load(p,allow_pickle=False) as q:
                    assert all(np.array_equal(q[h],arg) for h,arg in zip(('x','y','z','inside'),(x,y,z,inside)))
                    assert np.max(abs(q['alpha']-a[j]))<5e-5
                    allmass.append(dict(q))
            for key2 in ('lower','upper','early','early_hi'):log[key2]=np.stack([q[key2] for q in allmass])
        for group,mask in [(cat,inside),(cat+'_control',~inside)]:
            assert mask.any()
            rows.setdefault(group,[]).append((i,z[mask],{h:q[:,mask] for h,q in log.items()}))
    return rows,vehicle
def avg(a):
    if not a.size:return None
    return float(a.mean(dtype='d'))
def summarize(items,names):
    z=np.concatenate([v[1] for v in items])
    x={key:np.hstack([p[key] for i,r,p in items]) for key in items[0][2]}
    a=x['alpha'];d=x['error'];tol=.15+.025*z
    cover=a>=.5;valid=a>=.1;close=np.abs(d)<=tol
    good=cover&close
    joint=cover.all(0)
    out=dict(n=len(z),all_high=int(joint.sum()),by_method={},paired={})
    for j,k in enumerate(names):
        stat=dict(avg_alpha=avg(a[j]),covered=int(cover[j].sum()),hole=int((~valid[j]).sum()),accurate=int(good[j].sum()),
            accurate_thin=int((valid[j]&~cover[j]&close[j]).sum()),false_early=int((cover[j]&(d[j]<-tol)).sum()),
            false_behind=int((cover[j]&(d[j]>tol)).sum()),all_high_mae=avg(abs(d[j,joint])),own_high_mae=avg(abs(d[j,cover[j]])),
            sweep={str(th):int(((a[j]>=th)&close[j]).sum()) for th in (.1,.3,.5,.7,.9)})
        if 'lower' in x:
            for label,l,h in [('near','lower','upper'),('free','early','early_hi')]:
                stat[label]=[avg(x[u][j]) for u in (l,h)]
                stat[label+'_50']=[int((x[u][j]>=.5).sum()) for u in (l,h)]
            stat['close_no_near']=[int((good[j]&(x[u][j]<.5)).sum()) for u in ('upper','lower')]
        out['by_method'][k]=stat
    for p,u in enumerate(names):
        for j,k in enumerate(names):
            if j<=p:continue
            both=cover[p]&cover[j]
            lose=good[p]&~good[j]; gain=~good[p]&good[j]
            out['paired'][u+k]=dict(n=int(both.sum()),mae=[avg(abs(d[w,both])) for w in (p,j)],lost=int(lose.sum()),gain=int(gain.sum()),
                lost_coverage=int((lose&~cover[j]).sum()),retained=int((good[p]&good[j]).sum()))
    return out
def actors(arr,names):
    i,af,ar,df,dr,zf,zr=zip(*arr)
    af,ar,df,dr=map(np.hstack,(af,ar,df,dr))
    zf,zr=map(np.concatenate,(zf,zr))
    ok=(af>=.5)&(ar>=.5);joint=ok.all(0)
    q=dict(n=ok.shape[1],all_views=int(joint.sum()),by_method={})
    for j,k in enumerate(names):
        close=(abs(df[j])<=.15+.025*zf)&(abs(dr[j])<=.15+.025*zr)
        q['by_method'][k]=dict(dual=int(ok[j].sum()),close=int((ok[j]&close).sum()),
            front=avg(abs(df[j,joint])),right=avg(abs(dr[j,joint])),residual=avg(abs(df[j,joint]-dr[j,joint])))
    return q
def run(names,probe=True,write=True):
    assert names.startswith('AB')
    rows,vehicle=data(names,probe)
    groups={g:summarize(block,names) for g,block in rows.items()}
    by_raw={g:{str(v[0]):summarize([v],names) for v in block} for g,block in rows.items()}
    for g,l in [('right',4304),('late',12881)]:
        assert groups[g]['n']==l
    assert [groups['right']['by_method'][n]['accurate'] for n in 'AB']==[2446,1699]
    local={};incl={}
    for k in names[1:]:
        v=G/k/'analysis'
        vh=read(v/'four.json')
        ph=read(v/'support_pair.json')
        assert vh['checkpoints']==ph['checkpoints']
        for g in ('front','right','late'):
            assert ph['summary'][g]['conflict']['static']['median']['strong_ok']==groups[g]['by_method'][k]['accurate']
        for n,t in [('A','road'),(k,'median')]:
            q=dict(checkpoint=vh['checkpoints'][int(t=='median')],summary=vh['summary'][t],matched=vh['matched'][t],behind={})
            for g in ('front','right','late'):
                b=ph['summary'][g]['behind'];r=b['delete'][t]
                q['behind'][g]=dict(n=b['n'],**{h:r[h] for h in ('weak','strong_ok','alpha_coverage','valid_mae_m')})
            if n in local:assert local[n]==q
            local[n]=q
        incl[k]={t:sha(v/t) for t in ('four.json','support_pair.json')}
    result=dict(labels=list(names),source=sha(__file__),inputs=incl,groups=groups,by_raw=by_raw,actors=actors(vehicle,names),audit=local)
    if probe:
        result['mass']={n:read(G/n/'mass/receipt.json') for n in names}
    if write:m.save(REC/'road.json',result)
    for g in ('right','late','front','right_control'):
        print(g,{k:[v[t] for t in ('covered','accurate','all_high_mae')] for k,v in groups[g]['by_method'].items()})
    print(result['actors'])
    return result
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':evidence(sys.argv[2])
    elif mode=='test':run('AB',False,False)
    elif mode=='all':run('ABCDE')
    else:raise ValueError(mode)

