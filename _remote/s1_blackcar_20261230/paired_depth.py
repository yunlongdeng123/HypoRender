"""Compose paired-beam checks from the same native render used for image metrics."""
import json,hashlib
from pathlib import Path
import numpy as np
W=Path('/root/autodl-tmp/_wsjob')
REF=W/'s1_registration_20261227/ref'
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def refdata():
    assert sha(REF/'index.json')=='f71ccb29354ab63c8e0aa000785a88342a769c07f1357ee34d2fac77b5777c7f'
    ref=read(REF/'index.json')
    keep=[r for r in ref['rows'] if r['usable']>=30]
    assert len(keep)==48 and sum(r['usable'] for r in keep)==6359
    return ref['paths'],keep
def brief(data):
    z=data['z'];a=data['alpha'];ref=data['ref']
    cov=a>=.5
    hit=cov&(abs(z-ref)<=.15+.025*ref)
    late=cov&(z-ref>.15+.025*ref)
    out=dict(n=len(ref),both=int(hit.all(1).sum()),covered=int(cov.all(1).sum()),
        both_owner=int((data['owner']>=.5).all(1).sum()),dynamic_when_missed=int(((data['owner']>=.5).all(1)&~hit.all(1)).sum()))
    for i,s in enumerate(('front','side')):
        out[s]=dict(owner=float(data['owner'][:,i].mean()),static=float(data['static'][:,i].mean()),
               hit=int(hit[:,i].sum()),far=int(late[:,i].sum()),low=int((~cov[:,i]).sum()),near=int((cov&~late&~hit)[:,i].sum()))
        if 'delete_z' in data:
            da,depth=data['delete_alpha'][:,i],data['delete_z'][:,i]
            sign=depth-ref[:,i];tol=.15+.025*ref[:,i]
            covered=da>=.5
            out[s].update(after_delete_hit=int((covered&(abs(sign)<=tol)).sum()),
                 after_delete_low=int((~covered).sum()),after_delete_far=int((covered&(sign>tol)).sum()),
                 after_delete_near=int((covered&(sign< -tol)).sum()))
    return out
class Paired:
    def __init__(self):
        self.paths,self.rows=refdata()
        self.data={}
    def sample(self,stem,actors,pkg,scale,deleted=False,baseline=None):
        for filename,pin in self.paths.get(stem,{}).items():
            p=REF/filename
            assert sha(p)==pin
            with np.load(p,allow_pickle=False) as f:
                tag=int(f['tag'])
                if deleted and tag!=4:continue
                valid=f['valid']
                if valid.sum()<30:continue
                x,y=np.floor(f['uv'][valid]+.5).astype('i').T
                entry=dict(ref=f['z'][valid],beam=f['beam'][valid])
            if baseline:
                with np.load(baseline/filename,allow_pickle=False) as v:
                    entry.update({k:v[k][valid,0].astype('d') for k in ('z','alpha','owner','static')})
            else:
                import torch
                xx=torch.as_tensor(x,dtype=torch.long,device=pkg['alpha'].device)
                yy=torch.as_tensor(y,dtype=torch.long,device=pkg['alpha'].device)
                def at(t):return t[yy,xx].cpu().numpy()
                a=at(pkg['alpha'][0])
                z=at(pkg['depth'][0])/np.maximum(a,1.e-6)/scale
                if deleted:
                    self.data[filename].update(delete_z=z.astype('d'),delete_alpha=a.astype('d'))
                    continue
                entry.update(z=z.astype('d'),alpha=a.astype('d'),owner=at(pkg['feature'][5+list(actors).index(tag)]).astype('d'),
                             static=at(pkg['feature'][4]).astype('d'))
            assert all(np.isfinite(q).all() for q in entry.values())
            assert filename not in self.data
            self.data[filename]=entry
    def finish(self,tag):
        assert len(self.data)==96
        rows={}
        samples=[]
        for v in self.rows:
            a,b=(self.data[v['name']+'_'+str(k)+'.npz'] for k in [1,v['side']])
            assert np.array_equal(a['beam'],b['beam']) and len(a['beam'])==v['usable']
            t={key:np.column_stack([a[key],b[key]]) for key in a.keys()&b.keys()}
            if v['actor']=='a3' and v['raw']==79 and tag!='fixture':
                assert 'delete_alpha' in t
            rows[v['name']]=brief(t);samples.append(t)
        def merge(group):
            return brief({k:np.vstack([s[k] for s in group]) for k in set.intersection(*(set(t) for t in group))})
        all_units=merge(samples)
        black=merge([t for v,t in zip(self.rows,samples) if v['actor']=='a3'])
        focus=rows['079_FR_a3']
        assert all_units['n']==6359 and black['n']==1055 and focus['n']==313
        return dict(index_sha256=sha(REF/'index.json'),source=sha(Path(__file__)),n_pairs=len(rows),all=all_units,
              black=black,raw079=focus,rows=rows)
if __name__=='__main__':
    for label,path in [('U10','s1_vehicle_b6_20261229'),('V10','s1_vehicle_guarded_20261230')]:
        q=Paired()
        for stem in q.paths:q.sample(stem,[],None,None,baseline=W/path/'score'/label/'rays')
        result=q.finish('fixture')
        ref=read(ROOT.parent/'s1_vehicle_policy_20261230/benchmark'/(label+'.json'))['geometry']['rows']
        assert all(result['rows'][v['name']]['both']==v['good'][0] for v in ref)
        print(label,result['all']['both'],result['raw079'])
