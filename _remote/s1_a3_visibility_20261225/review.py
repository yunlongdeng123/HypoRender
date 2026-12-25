"""Same-intersection depth comparison; visibility and support are reported separately."""
from measure import *
def main():
    prep=read(REC/'pre.json')
    comp=read(REC/'comparison.json')
    labels=comp['variants']
    logs=[read(REC/(t+'.json')) for t in labels]
    controls=[];depths=[];retained=[]
    totals=[]
    for i in FOUR:
        vs={k:[load(i,k,prep,[log]) for log in logs] for k in [1,3]}
        hit=[];errors=[]
        for k in [1,3]:
            x,y,z,beam=vs[k][0]['common'].T;x=x.astype(int);y=y.astype(int)
            hit.append(np.stack([d['a3'][y,x]>=.5 for d in vs[k]]))
            errors.append(np.stack([d['a3z'][y,x]-z for d in vs[k]]))
        h=np.logical_and(*hit)
        both=np.logical_and(*h)
        counts=dict(raw=i,total=len(both),both=int(both.sum()),lost=int((h[0]&~h[1]).sum()),gained=int((~h[0]&h[1]).sum()))
        controls.append(counts)
        depths.append(np.stack(errors)[:,:,both])
        for k in (1,3):
            a,b=vs[k]
            car=cv2.erode(((a['o']==4)&np.isin(a['sem'],range(13,19))&a['valid']).astype('B'),np.ones((5,5),'B'))>0
            c=np.where(car)
            if not len(c[0]):continue
            retained.append(dict(raw=i,k=k,core=len(c[0]),lost=int(((a['a3']>=.5)&(b['a3']<.5)&car).sum()),
                gained=int(((b['a3']>=.5)&(a['a3']<.5)&car).sum())))
    q=np.concatenate(depths,axis=-1)
    for j in range(2):totals.append(dict(front=summary(abs(q[0,j])),right=summary(abs(q[1,j])),
         delta_of_signed_errors=summary(abs(q[0,j]-q[1,j]))))
    report=dict(shared_n=q.shape[-1],method_order=labels,coverage=controls,depth=totals,core=retained)
    print(report)
    recovery=read(REC/'reveal.json')
    out={}
    for group,sel in [('four',FOUR),('late',LATE)]:
        rows=[r for r in recovery['rows'] if r['raw'] in sel]
        out[group]={f:{k:sum(r[f][k] for r in rows) for k in rows[0][f]} for f in ['reveal','control']}
        out[group]['core']=sum(r['core'] for r in rows)
    print(out)
    save(REC/'review.json',dict(common=report,background=out))
    assert all(comp['summary'][v]['four']['shadow_max']==0 and comp['summary'][v]['late']['shadow_max']==0 for v in labels)
    assert comp['replay']['p01']['exact']==22 and len(comp['unchanged_delete_static'])==17
    assert comp['matched']['c01']['both']<comp['matched']['p01']['both'] and comp['summary']['c01']['four']['strong']==0
    save(REC/'decision.json',dict(checkpoint=PIN,baseline='p01',candidate='c01',adopt=False,clip=False,
        training_updates=0,reason='Road obstruction reduced at a cost to both-view coverage, matched depth and core appearance',
        next='Protect measured vehicle surfaces and penalize a3 opacity ahead of verified training road returns. Same four held times before any clip.'))
if __name__=='__main__':main()
