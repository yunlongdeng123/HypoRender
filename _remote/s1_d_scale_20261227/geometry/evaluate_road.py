"""Frozen visible road, strict behind-a3 witnesses, and paired actor depth."""
from inputs import *
import tempfile,functools

@functools.lru_cache(maxsize=1)
def witnesses():
    path=m.H/'world_support.npz'
    prev=read(m.REC/'reveal.json')
    assert m.sha(path)==prev['source']
    with np.load(path,allow_pickle=False) as f:
        xyz=f['xyz'];raws=f['raws']
    assert len(raws)==len(xyz)==prev['count'] and xyz.shape[1]==3
    assert set(map(int,np.unique(raws)))=={i for i in range(199) if i%5!=4}
    views={(v['raw'],v['camera']):v for v in read(next(p for p in sp.PINS if p.name=='views.json'))}
    ref={(r['raw'],r['k']):r for r in prev['rows']}
    out={}
    for i,k in m.pairs('probe'):
        if k==2:continue
        v=views[i,m.CAM[k]]
        assert i%5==4 and not v['train'] and (v['H'],v['W'])==(320,480)
        out[i,k]=(*sp.project(xyz,raws,i,v),ref[i,k],v)
    assert set(out)==set(ref)
    return out

def evidence(names):
    # The archived paired scorer's second slot is called "median".
    # Here it represents the current D checkpoint, never the old B model.
    local={}
    for n in names[1:]:
        f.R=JOB[n]
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            f.REC=Path(tmp)
            f.check()
            vh=read(f.REC/'four.json')
        for idx,(name,slot) in enumerate([('A','road'),(n,'median')]):
            q=dict(checkpoint=vh['checkpoints'][idx],summary=vh['summary'][slot],
                   matched=vh['matched'][slot],behind={})
            if name in local:assert local[name]==q
            local[name]=q
    return local

def static_depth_check(d,logs,prep,i,k):
    obs,z0,prior,v=witnesses()[i,k]
    key=f'{i:03}_{k}'
    for log,entry in zip(logs,d):
        row=log['views'][key]
        assert row['camera_time']==v['model_timestamp'] and row['roster']==prep['views'][key]['world']
        assert row['delete_a3_max']==0 and row['other_masks_match'] and row['shadow_only_geometry_equal']
        assert all(np.array_equal(d[0][field],entry[field]) for field in ('rays','sem','valid','added','safe','o'))
    cohorts,_=sp.select(d[0],obs,z0,prior)
    return sp.metrics(d,cohorts['behind'],True)

def behind_breakdown(blocks,names,local):
    results={}
    for cat,parts in blocks.items():
        b={k:np.concatenate([p[k] for p in parts],axis=-1) for k in parts[0]}
        z=b['z'];a=b['delete_a'];dz=b['delete_dz']
        # These are training-only road witnesses behind held-out actor returns,
        # not measured post-deletion depths.
        detail=summarize([(0,z,dict(alpha=a,error=dz))],names)
        for j,k in enumerate(names):
            q=sp.outcome(a[j],dz[j],sp.tol(z))
            local[k]['behind'][cat]=dict(n=len(z),**{h:q[h] for h in ('weak','strong_ok','alpha_coverage','valid_mae_m')})
            assert detail['by_method'][k]['accurate']==q['strong_ok']
            detail['by_method'][k]['other_vehicle']=int((b['dynamic'][j]>=.1).sum())
        results[cat]=detail
    return results

def data(names,probe):
    prep,alllogs=logs(names)
    rows={}; vehicle=[]; hidden={}
    for i,key,c,x,y,z,inside in paths():
        k=int(key[-1])
        d=[m.load(i,k,prep,[p]) for p in alllogs]
        cat=('front' if k==1 else 'right') if i in m.FOUR else 'late'
        hidden.setdefault(cat,[]).append(static_depth_check(d,alllogs,prep,i,k))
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
                root=ROOT[name]/'mass'
                p=root/(key+'.npz')
                check=read(root/'receipt.json')
                assert sha(p)==check['rows'][key]['sha'] and check['checkpoint']==alllogs[j]['checkpoint']
                assert check['source']==mass_pin(name)
                with np.load(p,allow_pickle=False) as q:
                    assert all(np.array_equal(q[h],arg) for h,arg in zip(('x','y','z','inside'),(x,y,z,inside)))
                    assert np.max(abs(q['alpha']-a[j]))<5e-5
                    allmass.append(dict(q))
            for key2 in ('lower','upper','early','early_hi'):log[key2]=np.stack([q[key2] for q in allmass])
        for group,mask in [(cat,inside),(cat+'_control',~inside)]:
            assert mask.any()
            rows.setdefault(group,[]).append((i,z[mask],{h:q[:,mask] for h,q in log.items()}))
    return rows,vehicle,hidden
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
    q['paired']={}
    for j,k in enumerate(names):
        for h in range(j):
            mask=ok[h]&ok[j]
            q['paired'][names[h]+k]=dict(n=int(mask.sum()),
                front=[avg(abs(df[r,mask])) for r in (h,j)],right=[avg(abs(dr[r,mask])) for r in (h,j)],
                residual=[avg(abs(df[r,mask]-dr[r,mask])) for r in (h,j)])
    return q
def run(names):
    inputs=verify_inputs(names)
    local=evidence(names)
    rows,vehicle,hidden=data(names,True)
    groups={g:summarize(block,names) for g,block in rows.items()}
    by_raw={g:{str(v[0]):summarize([v],names) for v in block} for g,block in rows.items()}
    assert groups['right']['n']==4304 and groups['late']['n']==12881
    assert [groups['right']['by_method'][n]['accurate'] for n in ('A','D')]==[2446,3928]
    behind=behind_breakdown(hidden,names,local)
    for name in names:
        assert local[name]['checkpoint']==inputs[name]['checkpoint']
    return dict(labels=list(names),source=sha(__file__),inputs=inputs,
        groups=groups,by_raw=by_raw,actors=actors(vehicle,names),audit=local,behind=behind,
        mass={n:read(ROOT[n]/'mass/receipt.json') for n in names})
