"""Same beam depth/ownership. Equal unit and point-weighted summaries, retaining failed matches."""
from registration import *
from collections import Counter
names=['D15','H15','Omni']
om=read(O/'omni/complete.json')
meta={Path(r['path']).stem:r for r in om['rows']}
pr={n:read(O/n/'pass.json') for n in names[:2]}
assert len(meta)==117 and all(p['ray_index']==sha(O/'ref/index.json') for p in pr.values())
def measure(row):
    out=[]
    for j in (1,row['side']):
        stem=f"{row['raw']:03}_{m.CAM[j]}";key=f"{row['name']}_{j}.npz"
        pin=idx['paths'][stem][key]
        assert sha(O/'ref'/key)==pin
        with np.load(O/'ref'/key) as f:
            mask=f['valid'];uv=f['uv'][mask];z=f['z'][mask];core=f['core'][mask]
        mm=meta[stem]
        file=O/'omni/renders'/(stem+'.npz')
        assert mm['npz_sha256']==sha(file)
        x,y=np.floor(uv[:,None,:]+np.array([.5,0])[None,:,None]).astype(int).transpose(2,0,1)
        with np.load(file) as f:
            others={'z':f['depth'][y,x],'alpha':f['opacity'][y,x]}
        dv=[]
        for l in names[:2]:
            p=O/l/key
            assert pr[l]['files'][key]==sha(p)
            with np.load(p) as u:dv.append({k:u[k][mask] for k in u.files})
        data={k:np.stack([t[k] for t in dv+([others] if k in others else [])],-1) for k in dv[0]}
        out.append(dict(**data,ref=z,core=core))
    return {k:np.stack([t[k] for t in out],1) for k in out[0]}

def stats(k,r=0):
    def a(t):return k[t][:,:,r,:]
    dz=a('z')-k['ref'][:,:,None];dv=abs(dz); valid=(a('alpha')>=.5).all(1)
    ok=valid&(dv<=(.15+.025*k['ref'][:,:,None])).all(1)
    use=valid.all(1);solo=(a('solo_alpha')>=.5).all((1,2))
    def mean(y):return y.mean(0).tolist() if len(y) else None
    return dict(n=len(dz),joint=int(use.sum()),covered=valid.sum(0).tolist(),good=ok.sum(0).tolist(),rate=mean(ok),
        mae=mean(dv[use].mean(1)),p90=np.percentile(dv[use].mean(1),90,axis=0).tolist() if use.any() else None,
        bias=mean(dz[use]),by_cam=mean(dv[use]),gap=mean(abs(dz[use,0]-dz[use,1])),median=np.median(dv[use].mean(1),0).tolist() if use.any() else None,
        alpha=mean(a('alpha')),owner=mean(a('owner')),background=mean(a('static')),id_ok=(a('owner')>=.5).all(1).sum(0).tolist(),
        solo=mean(abs(a('solo_z')[solo]-k['ref'][solo,:,None]).mean(1)),solo_n=int(solo.sum()),z=mean(k['ref']))
def join(seq):return {k:np.concatenate([s[k] for s in seq]) for k in seq[0]}

def run():
    for row in meta.values():
        assert sha(row['path'])==row['sha256'] and sha(row['npz'])==row['npz_sha256']
    values={};groups={}
    for row in idx['rows']:
        if row['usable']<30:continue
        n=row['name'];k=measure(row)
        values[n]=k
        _,d,h=row['px']
        for key in ('all',row['actor'],row['pair'],'failed' if h is None else 'success','lost' if h is None and d is not None else 'gained' if h is not None and d is None else 'steady' if h is not None else 'shared_failure','a7_failed' if h is None and row['actor']=='a7' else None):
            if key:groups.setdefault(key,[]).append(n)
    units={n:stats(k) for n,k in values.items()};summary={}
    for g,names0 in groups.items():
        kv=join([values[n] for n in names0]);core=kv['core'].all(1)
        equal={t:np.mean([units[n][t] for n in names0 if units[n][t] is not None],0).tolist() for t in ('mae','rate','by_cam','gap','owner','solo')}
        summary[g]=dict(units=len(names0),equal=equal,pooled=stats(kv),alt=stats(kv,1),core=stats({k:x[core] for k,x in kv.items()}) if core.any() else None)
        print(g,len(names0),'MAE',np.round(equal['mae'],3),'pass',stats(kv)['good'],'of',len(core),'solo',np.round(equal['solo'],3))
    for k,r in units.items():
        print(k,r['n'],r['joint'],np.round(r['mae'],3),r['good'], np.round(r['owner'],2).ravel())
    save(B/'records/depth.json',dict(order=names,source=sha(__file__),groups=summary,units=units))
    receipt=dict(omni={k:v for k,v in om.items() if k!='rows'},proof={l:{k:v for k,v in p.items() if k not in ('files','road_terms')} for l,p in pr.items()},
        checks={l:sha(O/l/'pass.json') for l in pr},omni_proof=sha(O/'omni/complete.json'),ray_index=sha(O/'ref/index.json'),segment=idx['segment'],motion=idx['motion'])
    save(B/'records/replay.json',receipt)
    components={l:pr[l]['road_terms'] for l in names[:2]}
    save(B/'road/weights.json',dict(order=['near','surface','far_to_2tol','beyond_2tol'],definition='Normalized alpha and contribution to signed depth residual in m. Tolerance t=0.15+0.025*Z. Bins split at -t, +t, +2t.',values=components))
    for condition in ('far','near','pass'):
        seq=[(d,h) for d,h in zip(*components.values()) if h['state']=='lost' and h['direction']==condition]
        assert all((d['raw'],d['camera'],d['beam'])==(h['raw'],h['camera'],h['beam']) for d,h in seq)
        for field in ('mass','dz'):
            v=np.array([[k[field] for k in pair] for pair in seq]);print(condition,field,len(seq),v.mean(0),np.diff(v,axis=1).mean(0))
if __name__=='__main__':run()

