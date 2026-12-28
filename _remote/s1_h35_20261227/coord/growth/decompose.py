"""Separate UID turnover from surviving-particle change on fixed a11 co-observation rays."""
from probes import *
import inspect
source=inspect.getsource(project)
assert source.count('        hits.extend(idx.tolist())')==1
scope=vars().copy()
exec(compile(source.replace('        hits.extend(idx.tolist())','        selected_weights.append(w)\n        hits.extend(idx.tolist())'),'<collect-positive-weights>','exec'),scope)

def capture(tag,groups,control):
    with np.load(N/(tag+'.npz')) as f:
        x=f['xyz'];sd=np.exp(f['sd'])/fac;op=expit(f['op']);q=f['q'];u=f['uid'];l=f['lineage'];b=f['birth'];nxt=int(f['next_uid'])
    result={}
    for (raw,camera),items in groups.items():
        if not any(v=='a11' for _,v,_,_ in items):continue
        view=views[raw,camera];pose=T@view['T_source_world_from_camera'];pose[:3,:3]/=fac
        K=np.diag([2.,2.,1])@view['K'];rot=pose[:3,:3]
        t=(x-pose[:3,3])@rot/fac
        use=np.flatnonzero((t[:,2]>.2)&(t[:,2]<=10)&(op>=1./255))
        for name,vehicle,p,d in items:
            if vehicle!='a11':continue
            scope['selected_weights']=[]
            mass,hits,coeff,att=scope['project'](p,d,rot,sd,q,op,l,u,K,use,t[use])
            assert abs(att.mean()-control[name]['mass'])<1.e-7
            weights=scope['selected_weights']
            w=np.vstack(weights) if weights else np.zeros((0,len(d)))
            assert np.max(abs(1.-np.prod(1.-w,0)-att))<1.e-7
            result[name]=(u[hits],l[hits],w,b[hits])
    return (u,nxt,result)
def lin(a,b):
    uid_a,next_a,rows_a=a
    uid_b,next_b,rows_b=b
    common=np.intersect1d(uid_a,uid_b,assume_unique=True)
    assert np.array_equal(common,uid_b[uid_b<next_a])
    def one(x,y,root):
        ua,la,wa,ba=x;ub,lb,wb,bb=y
        sub_a=(la==root) if root else np.ones(len(ua),bool)
        sub_b=(lb==root) if root else np.ones(len(ub),bool)
        dead=sub_a&~np.isin(ua,common)
        fresh=sub_b&(ub>=next_a)
        assert not np.isin(ub[fresh],common).any()
        def calc(w):
            return [float(np.mean(1.-np.prod(1.-w,axis=0))),float(np.mean(-np.log1p(-w).sum(0)))]
        fa,fb,ca,cb=np.asarray([calc(w) for w in (wa[sub_a],wb[sub_b],wa[sub_a&~dead],wb[sub_b&~fresh])])
        deleted=ca-fa;update=cb-ca;add=fb-cb
        np.testing.assert_allclose(deleted+update+add,fb-fa)
        return dict(old=fa.tolist(),new=fb.tolist(),delta=(fb-fa).tolist(),lost=deleted.tolist(),shared=update.tolist(),newborn=add.tolist(),
            hit_count=[int(sub_a.sum()),int(sub_b.sum())],hit_dead=int(dead.sum()),hit_fresh=int(fresh.sum()),
            hit_same=int(len(np.intersect1d(ua[sub_a],ub[sub_b]))))
    def mean(arr):
        return {k:np.mean([r[k] for r in arr],axis=0).tolist() for k in ('old','new','delta','lost','shared','newborn')}
    record={}
    for seed,name in [(0,'all'),(394304,'family394304')]:
        result={k:one(v,rows_b[k],seed) for k,v in rows_a.items()}
        record[name]=dict(mean=mean(list(result.values())),by_packet=result)
    return record
def main():
    p=read(A/'probes.json')
    assert p['source']==sha(A/'probes.py')
    groups=packet_groups()
    out=dict(script=sha(__file__),projection=p['source'],control=sha(A/'probes.json'),
        method='Order [mean static attenuation, mean optical thickness]. Each record pairs the same 960x640 physical rays on the same raw. Each scalar is equal weighted over rays per observation and then over 8 a11 observations. Original UIDs absent from the later snapshot are removed first. Next change only the surviving UID layers to their later state, then add newly allocated UIDs. The first metric is path-dependent, the second additive. Shared includes changes of center, opacity, orientation, size, and arrival in or departure from these rays. Disappearance includes split and rejection. No counterfactual training or causality assignment.',
        transitions={})
    prev=None
    for tag in tags:
        cur=capture(tag,groups,{v['name']:v for v in p['tags'][tag]['records']})
        if prev:
            row=lin(prev,cur)
            out['transitions'][tag]=row
            print(tag,'mean',row['all']['mean'],'044',row['all']['by_packet'][key],flush=True)
        prev=cur
    save('decompose.json',out)
if __name__=='__main__':main()
