"""Paired transition counts at fixed held-out depth samples in right camera.
No candidate-based sample selection. RGB and alpha shown separately for both methods.
"""
from four import *
import cv2
cv2.setNumThreads(1)
folder=R.parent/'figures'
def summarize(items):
    alpha,z,err=[np.concatenate(x,axis=0) for x in zip(*items)]
    assert (alpha.shape==err.shape==(len(z),2))
    tol=.15+.025*z[:,None]
    acc=(np.abs(err)<=tol)
    state=np.where(alpha<.1,0,np.where(alpha<.5,np.where(acc,1,2),np.where(acc,3,4)))
    table=np.bincount(5*state[:,0]+state[:,1],minlength=25).reshape(5,5)
    low=alpha<.5
    hit=(state==3)
    lost=hit[:,0]&~hit[:,1]
    out=dict(n=len(z),matrix=table.tolist(),mean_alpha=alpha.mean(0,dtype='d').tolist(),median_alpha=np.median(alpha,0).tolist(),
        acc=acc.sum(0).tolist(),mae_all=np.abs(err).mean(0,dtype='d').tolist(),strong_ok=hit.sum(0).tolist(),
        lost=int(lost.sum()),gained=int((~hit[:,0]&hit[:,1]).sum()),lost_still_close_thin=int(table[3,1]),lost_alpha=int((lost&low[:,1]).sum()),
        fixed_alpha_error=np.abs(err[hit[:,0]]).mean(0,dtype='d').tolist(),
        thresholds=[dict(alpha=a,accurate_covered=((alpha>=a)&acc).sum(0).tolist(),
           covered=(alpha>=a).sum(0).tolist()) for a in (.1,.2,.3,.4,.5,.6,.7,.8,.9)])
    assert table.sum()==len(z)
    return out
def run():
    prep,logs=viewsets();groups={'right':[],'late':[]};views=[];display=[]
    sup=m.read(REC/'support_pair.json')
    for i in m.FOUR+m.LATE:
        pair=[m.load(i,3,prep,[log]) for log in logs]
        r=pair[0]
        x,y,z,owner,_=r['rays'].T
        x=x.astype(int);y=y.astype(int)
        use=(owner==0)&r['added'][y,x];x,y,z=x[use],y[use],z[use]
        assert (r['o'][y,x]==4).all()
        a=np.stack([d['static_alpha'][y,x] for d in pair],axis=1)
        err=np.stack([d['static_z'][y,x]-z for d in pair],axis=1)
        cohort='right' if i in m.FOUR else 'late'
        groups[cohort].append((a,z,err));v=summarize([(a,z,err)])
        v['raw']=i;views.append(v)
        if i in (69,94,194):
            def alpha(d):return np.repeat(np.rint(255*d['static_alpha'].clip(0,1)).astype('B')[...,None],3,axis=-1)
            display.append(np.hstack([pair[0]['delete'],pair[1]['delete'],alpha(pair[0]),alpha(pair[1])]))
    p=folder/'support.png'
    assert cv2.imwrite(str(p),np.vstack(display)[:,:,::-1])
    allfigs=[q for q in m.read(REC/'figures.json') if q['file']!=p.name]
    allfigs.append(dict(file=p.name,sha256=m.sha(p),bytes=p.stat().st_size,shape=list(np.vstack(display).shape)))
    m.save(REC/'figures.json',allfigs)
    out=dict(source=m.sha(Path(__file__)),inputs=m.sha(REC/'support_pair.json'),raws=views,
      states=['alpha<0.1','thin close','thin far','thick close','thick far'],
      transition='rows original, columns median. Thin 0.1<=alpha<0.5. Thick alpha>=0.5.',
      support_frames=[69,94,194],summary={})
    for label,pool in groups.items():
        z=out['summary'][label]=summarize(pool)
        ref=sup['summary'][label]['conflict']['static']
        assert z['lost']==ref['lost'] and z['gained']==ref['gained']
        print(label,z['strong_ok'],z['lost'],z['lost_still_close_thin'],z['mean_alpha'],z['matrix'][3])
        print([x['accurate_covered'] for x in z['thresholds']])
    m.save(REC/'transitions.json',out)
if __name__=='__main__':run()
