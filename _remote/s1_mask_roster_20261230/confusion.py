"""Per-ID return confusion, paired-view identity and exact views for inspection."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from laser import *
def alias(x):return 'a'+str(int(x)-1) if int(x) in ACT else str(int(x))
def collapse(data):
    out={}
    for vi,a in enumerate(ACT):
        same=data[a,a]
        miss=int(data[a].sum()-same)
        wrong={alias(b):int(data[a,b]) for b in ACT if b!=a and data[a,b]}
        foreign={alias(b):int(data[b,a]) for b in np.flatnonzero(data[:,a]) if b!=a}
        out[alias(a)]=dict(n=int(data[a].sum()),hit=int(same),wrong=wrong,foreign=foreign,
                    ignored=int(data[a,255]),bg=int(data[a,0]),fn=miss,fp=sum(foreign.values()))
    return out
def ingest(rec,scope,raw,k,v,a,idname):
    pid=a[idname+'_id']
    x=a[idname+'_x']; y=a[idname+'_y']; owner=a[idname+'_track']
    pred=v[y,x].astype('i')
    name=f'{raw:03}_{k}'
    rec['views'][name]=dict(samples=len(pred))
    for part in ['all',CAMS[k],('old_117' if raw%5==4 else 'old_480')]:
        np.add.at(rec['sum'][part],(owner,pred),1)
    if len(pid):
        assert pid.shape==np.unique(pid).shape
        for actor in ACT:
            s=owner==actor
            count=int(s.sum())
            f=(pred==actor)&~s
            p=int(f.sum())
            if count or p:
                q=pred[s]
                foreign={alias(b):int(n) for b,n in Counter(owner[f]).items()}
                wrong={alias(b):int(n) for b,n in Counter(q).items() if b in ACT and b!=actor}
                hit=int((q==actor).sum())
                sub=dict(n=count,hit=hit,fp=p,foreign=foreign,wrong=wrong)
                rec['views'][name][alias(actor)]=sub
    return pid,owner,pred
def paired(rec,active):
    for i,j in ((0,1),(0,2),(1,2)):
        p,a,b=active[i];q,c,d=active[j]
        _,s,t=np.intersect1d(p,q,return_indices=True,assume_unique=True)
        if not len(s):continue
        assert np.array_equal(a[s],c[t])
        for x in ACT:
            same=a[s]==x
            if not same.any():continue
            u=b[s][same];v=d[t][same]
            both=(u==x)&(v==x)
            mismatch=np.isin(u,ACT)&np.isin(v,ACT)&(u!=v)
            rec['pairs'][alias(x)]+=np.array([len(u),both.sum(),mismatch.sum()])
def summarize(rec):
    d={k:collapse(mat) for k,mat in rec['sum'].items()}
    for a in ACT:
        tag=alias(a);n,both,mismatch=map(int,rec['pairs'][tag])
        m=d['all'][tag];m['pairs']=dict(n=n,both=both,conflict=mismatch)
        obs=[(view,x[tag]) for view,x in rec['views'].items() if tag in x]
        ok=[(v,x) for v,x in obs if x['n']>=20]
        m.update(visible_views=len(ok),empty_views=sum(v['hit']==0 for _,v in ok),low_views=sum(v['hit']*2<v['n'] for _,v in ok))
        def best(z,score):
            if not z:return None
            s,x=max(z,key=lambda t:score(t[1]))
            return [s,x]
        m.update(most_foreign=best(obs,lambda x:x['fp']),most_missed=best(ok,lambda x:x['n']-x['hit']))
    return d
def scan(candidates=False):
    rows=views()
    ref=read(M/'laser/index.json')
    assert ref['source']==sha(HERE/'laser.py')
    kinds=['eval','train','old']+(['z25','z0'] if candidates else [])
    masks={s:dict(sum={k:np.zeros((256,256),'i8') for k in ['all','old_480','old_117',*CAMS]},
         views={},pairs={alias(a):np.zeros(3,'i8') for a in ACT}) for s in kinds}
    if candidates:assert (M/'zbuffer/manifest.json').exists()
    for i in range(199):
        active={s:[] for s in kinds}
        for k,cam in enumerate(CAMS):
            p=path(i,k)
            assert sha(p)==ref['files'][p.name]
            with np.load(p,allow_pickle=False) as f:a=dict(f.items())
            ev,side,valid,inst,sem=labels(rows[i,cam])
            layers=dict(eval=ev,train=raw_labels(i,'f') if not k else side,old=raw_labels(i,'u') if not k else side)
            if candidates:
                with np.load(M/'zbuffer'/f'{i:03}_{cam}.npz',allow_pickle=False) as f:
                    assert np.array_equal(f['legacy'],side)
                    layers.update({s:f[s] for s in ['z25','z0']})
            for s,v in layers.items():
                grid='tr' if s in ('old','train') else 'ev'
                active[s].append(ingest(masks[s],s,i,k,v,a,grid))
        for s in kinds:paired(masks[s],active[s])
    root=M/('candidate' if candidates else 'observed')
    root.mkdir(exist_ok=True)
    record=dict(method=sha(Path(__file__)),lidar=sha(M/'laser/index.json'),views=len(rows),protocol='Exposure interpolation when next sample exists, else raw pose. Exclude first 20 cm above bottom, nonunique 3D returns, and occluded returns using 3x3 nearest depth and 0.15+0.025Z tolerance. One point per track per pixel. Unassigned tracks counted in FP. Paired-view observations share the exact return.',summary={})
    for s,r in masks.items():
        result=summarize(r)
        vr=root/(s+'_views.json')
        save(vr,r['views'])
        result['views_sha']=sha(vr)
        record['summary'][s]=result
        total=sum(v['n'] for v in result['all'].values())
        print(s,total,sum(v['hit'] for v in result['all'].values()),sum(v['fp'] for v in result['all'].values()))
    save(root/'confusion.json',record)
    for a in ACT:
        tag=alias(a)
        print(tag,*[(v['hit'],v['n'],v['fp']) for v in [record['summary'][s]['all'][tag] for s in kinds]],flush=True)
    return record
if __name__=='__main__':scan('--candidate' in sys.argv)
