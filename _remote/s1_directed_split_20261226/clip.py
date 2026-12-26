"""Compare the two synchronized 15-frame render sets. Overlap with 4 exploratory frames reused."""
import paired as p
m=p.m;np=p.np
def run():
    prep,logs,_=p.inputs(False)
    assert m.read(p.HERE/'records/paired.json')['gate']['pass']
    counts={};data=[]
    for i in m.CLIP:
        row=dict(raw=i)
        for key,tag in enumerate(['road','split']):
            log=logs[key] if i in m.FOUR else m.read(p.ROOT/('clip_'+tag)/'complete.json')
            if i not in m.FOUR:log['tag']=str(p.ROOT/('clip_'+tag))
            src=log['views'];v=[m.load(i,k,prep,[log]) for k in [1,2,3]]
            assert all(src[f'{i:03}_{k}']['delete_a3_max']==0 for k in [1,2,3])
            assert not v[1]['a3'].any() and np.array_equal(v[1]['keep'],v[1]['delete'])
            match=m.match(i,[v[0],v[2]])
            roads=[p.c.collect(v[j],i,j+1) for j in [0,2]]
            row[tag]=dict(match=match,roads=[p.c.compact(r) for r in roads],
                centroid=[[float((q['a3']*ax).sum()/q['a3'].sum()) for ax in np.indices((320,480))[::-1]] for q in [v[0],v[2]]])
            if key==0:base=v
            else:
                for u,t in zip(base,v):
                    for field in ['static','delete','delete_id','static_alpha','delete_alpha']:
                        assert np.array_equal(u[field],t[field])
        data.append(row)
    for tag in ['road','split']:
        seq=[r[tag] for r in data]
        a=np.asarray([r['centroid'] for r in seq])
        counts[tag]={k:sum(r['match'][k] for r in seq) for k in ['both','close_both','n']}
        counts[tag].update(strong=sum(q['strong'] for r in seq for q in r['roads']),
            road=sum(q['n'] for r in seq for q in r['roads']),
            second_difference_mean_px=np.linalg.norm(np.diff(a,n=2,axis=0),axis=2).mean(0).tolist())
    print(counts)
    m.save(p.HERE/'records/clip.json',dict(rows=data,summary=counts,source=m.sha(p.Path(__file__))))
if __name__=='__main__':run()
