"""How far do 5K points move off the initially observed support? No retraining."""
import inspect,gc
import seed_lineage as s
from seed_lineage import HERE, np, cKDTree, digest
import json
def centers():
    src=inspect.getsource(s.init)
    names=['    body = np.empty_like(pooled)','        body[s], _ = knn(np.clip(local, -limit, limit), scale)','    return tag, stamp, pooled, mixed, no_mix, body, scale, cfg']
    edits=['    centers = np.empty_like(xyz)','        centers[s] = np.clip(local, -limit, limit)','    return tag, stamp, centers/scale, scale']
    for old,new in zip(names,edits):
        assert src.count(old)==1
        src=src.replace(old,new)
    env=dict(vars(s))
    exec(src,env)
    return env['init']()
def summarize(x,y):
    if not len(x):return {'n':0}
    return dict(n=len(x),nearest_cm=np.percentile(x,[50,90]).round(3).tolist(),parent_cm=np.percentile(y,[50,90]).round(3).tolist(),
       beyond_10cm=int((x>.1*100).sum()))
def measure(p,t0,stamp,xyz,scale):
    z,h,receipt=s.load_state(p)
    v=z['dynamic'];birth=z['local']['dynamic']['birth'].numpy()
    tags=v[18].cpu().numpy().ravel();line=v[14]['sgcm_lineage_v1']['lineage_ids'].numpy().ravel()
    assert np.array_equal(tags,t0[line])
    split=stamp[line]!=v[7].detach().numpy().ravel()
    assert not np.any((birth==0)&split)
    x=v[1].detach().numpy()/scale
    groups={}
    for t in np.unique(tags):
        w=tags==t
        a=x[w]
        dist=cKDTree(xyz[t0==t]).query(a,k=1,workers=1)[0]*100
        own=np.linalg.norm(a-xyz[line[w]],axis=1)*100
        assert (dist<=own+.0005).all()
        groups['a'+str(int(t)-1)]={name:summarize(dist[m],own[m]) for name,m in [
            ('all',np.ones(len(a),bool)),('original',birth[w]==0),('split_family',split[w]),('clones',(birth[w]>0)&~split[w])]}
    return dict(actors=groups,checkpoint=h)
if __name__=='__main__':
    t0,stamp,xyz,scale=centers()
    output=dict(source=digest(s.Path(__file__)),init=digest(s.Path(s.__file__)),units='cm, P50 and P90. Row-weighted, not visibility-weighted. Nearest distance is to any same-actor canonical seed; parent distance is to original source seed. A support diagnostic only; no independent surface truth.')
    for name,k in [('A','seed_lineage'),('P05','seed_P05')]:
        ref=json.loads((HERE/(k+'.json')).read_bytes())
        p=s.Path(ref['checkpoint']).parents[1]/'formal_SH/complete_005000.pt'
        q=measure(p,t0,stamp,xyz,scale)
        assert q['checkpoint']==json.loads((HERE/'score/records'/(name+'.json')).read_bytes())['checkpoint']
        for actor,group in q['actors'].items():
            assert group['all']['n']==ref['actors'][actor]['survivors']
            assert group['split_family']['n']==ref['actors'][actor]['split_marker']
        output[name]=q
        for a in ('a17','a3','a7','a9'):
            print(name,a,q['actors'][a]['all'],q['actors'][a]['split_family'].get('nearest_cm'))
        gc.collect()
    (HERE/'offsets.json').write_text(json.dumps(output,indent=1)+'\n')
