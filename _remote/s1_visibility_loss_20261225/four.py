"""Compare the new model to the frozen unmodified road-supervision 5K on identical rays."""
import sys,hashlib,json
from pathlib import Path
A=Path(__file__).resolve().parent
V=A.parent/'s1_a3_visibility_20261225'
sys.path.insert(0,str(V))
import measure as m
import compare as c
import numpy as np
W=m.W
R=W/A.name/'road'
REC=A/'records'
def viewsets():
    prep=m.read(m.REC/'pre.json')
    old=m.read(m.REC/'p01.json')
    new=m.read(R/'audit/complete.json')
    run=m.read(R/'job/complete.json')
    assert old['checkpoint']==m.PIN and new['checkpoint']==run['sha256']
    assert new['inputs']==old['inputs']==m.sha(m.REC/'pre.json') and new['source']==old['source']
    assert set(new['views'])==set(old['views'])
    new['tag']=str(R/'audit')
    return prep,[old,new]
def check():
    prep,logs=viewsets()
    methods=['road','visibility'];sums={};matched={};rows={};cuts={};arrays={}
    for tag,log in zip(methods,logs):
        data=[];ms=[];arrays[tag]={};by_cam=[]
        for i in m.FOUR+m.LATE:
            d={k:m.load(i,k,prep,[log]) for k in ([3] if i in m.LATE else m.CAM)}
            if i in m.FOUR:
                ms.append(m.match(i,[d[1],d[3]]))
                assert not np.any(d[2]['a3']) and np.array_equal(d[2]['keep'],d[2]['delete'])
            for k,x in d.items():
                if k==2:continue
                data.append(c.collect(x,i,k))
                if i in m.FOUR:
                    u,v,z,beam=x['common'].T;u=u.astype(int);v=v.astype(int)
                    arrays[tag][i,k]=np.c_[beam,x['a3'][v,u],x['a3z'][v,u]-z]
        rows[tag]=[c.compact(r) for r in data];cuts[tag]=ms
        sums[tag]={name:c.summarize([r for r in data if r['raw'] in times and r['k'] in cams]) for name,times,cams in [
            ('four',m.FOUR,(1,3)),('front',m.FOUR,(1,)),('right',m.FOUR,(3,)),('late',m.LATE,(3,))]}
        matched[tag]=c.scores(ms)
    ref=m.read(m.REC/'comparison.json')
    for group in sums['road']:
        a=sums['road'][group];b=ref['summary']['p01'][group]
        for k in ('strong','n','vehicle_core','other_hits','deleted_poor','core_low','weak'):assert a[k]==b[k]
    assert matched['road']['both']==965
    common=[];joint=[]
    for i in m.FOUR:
        # method, camera, point, (beam, mass, signed depth error)
        q=np.stack([np.stack([arrays[t][i,k] for k in (1,3)]) for t in methods])
        assert np.all(q[:,:,:,0]==q[0,0,:,0])
        hits=(q[:,:,:,1]>=.5).all(1)
        ok=hits.all(0)
        common.append(q[:,:,ok,2])
        joint.append(dict(raw=i,points=len(ok),retained=int(ok.sum()),lost=int((hits[0]&~hits[1]).sum()),gained=int((~hits[0]&hits[1]).sum())))
    x=np.concatenate(common,axis=-1)
    assert x.shape[-1]>0
    depth={t:dict(front=m.summary(abs(row[0])),right=m.summary(abs(row[1])),residual=m.summary(abs(row[0]-row[1]))) for t,row in zip(methods,x)}
    out=dict(checkpoints=[l['checkpoint'] for l in logs],held=m.FOUR,late=m.LATE,unchanged_left=True,
       summary=sums,matched=matched,rows=rows,by_raw=cuts,shared=joint,depth=depth,
       score_sha=m.sha(Path(__file__)),previous_sha=m.sha(m.REC/'comparison.json'))
    m.save(REC/'four.json',out)
    print('paired',matched,depth)
    for t in methods:
        for k,q in sums[t].items():print(t,k,q['strong'],q['n'],q['core_rgb']['mean'],q['core_low'],q['road_depth']['mean'])
if __name__=='__main__':check()
