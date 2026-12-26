"""Held-out a3 deletion. Adapted from the pinned D-scale disocclusion.py."""
import evaluate_road as road
from inputs import m,logs,NAMES,sp,cv2,np,sha,read,REC
def run(figs):
    rec=read(REC/'deletion.json')
    prep,ll=logs(NAMES);stats={};items=[]
    for k,label in [(1,'front'),(3,'right')]:
        raw=[]
        for i in m.FOUR:
            d=[m.load(i,k,prep,[w]) for w in ll]
            u=d[0];obs,z,prior,view=road.witnesses()[i,k]
            core=cv2.erode(((u['o']==4)&np.isin(u['sem'],range(13,19))&u['valid']).astype('B'),np.ones((5,5),'B'))>0
            y,x=np.where(core&obs);t=z[y,x];threshold=sp.tol(t)
            strict=np.zeros_like(obs)
            sy,sx,sz=sp.select(u,obs,z,prior)[0]['behind'];strict[sy,sx]=True
            rows=[];images=[]
            for n,q in zip(NAMES,d):
                a=q['delete_alpha'][y,x];err=q['delete_z'][y,x]-t
                static=q['static_z'][y,x]-t
                visible=(a>=.5)
                correct=visible&(abs(err)<=threshold)
                near=visible&(err< -threshold)
                far=visible&(err>threshold)
                keep=~(q['delete_vehicles'][y,x]>=.1)
                matching=(q['static_alpha'][y,x]>=.5)&(static< -threshold)
                assert np.all(visible==(correct|near|far))
                if k==1 and i in [69,79,84]:
                    canvas=(q['delete'].astype(float)*.48).astype('B')
                    canvas[y,x]=[249,188,83]
                    canvas[y[correct],x[correct]]=[68,230,172]
                    canvas[y[near],x[near]]=[255,78,94]
                    canvas[y[far],x[far]]=[86,168,255]
                    images.append(np.hstack([q['keep'],q['delete'],canvas]))
                rows.append(dict(near=near,far=far,correct=correct,thin=~visible,early_static=matching,
                    clean_static=keep&matching&near,strict=strict[y,x],dz=err,ref=t,alpha=a))
            if images:
                p=figs/f'front{i:03}.png'
                assert cv2.imwrite(str(p),np.vstack(images)[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,5])
                items.append(dict(file=p.name,bytes=p.stat().st_size,sha256=sha(p)))
            raw.append((i,rows))
        def combine(sets):
            packed=[{k:np.concatenate([v[j][k] for i,v in sets]) for k in sets[0][1][0]} for j in range(len(NAMES))]
            data={}
            for n,q in zip(NAMES,packed):
                hit=q['near'];narrow=hit&q['strict']
                data[n]=dict(supported=len(hit),accurate=int(q['correct'].sum()),early=int(hit.sum()),late=int(q['far'].sum()),
                    thin=int(q['thin'].sum()),early_static=int(q['early_static'].sum()),early_no_vehicle=int(q['clean_static'].sum()),
                    early_dz_p50=float(np.median(q['dz'][hit])) if hit.any() else None,
                    early_dz_p10=float(np.percentile(q['dz'][hit],10)) if hit.any() else None,
                    strict=int(q['strict'].sum()),strict_early=int(narrow.sum()),strict_clean=int((narrow&q['clean_static']).sum()))
            for j,base in enumerate(NAMES[1:3],start=1):
                lost=packed[j]['correct']&~packed[-1]['correct']
                q=packed[-1]
                gain=~packed[j]['correct']&q['correct']
                strict=q['strict']
                assert np.array_equal(packed[j]['strict'],strict)
                data[base+'_to_'+NAMES[-1]]=dict(lost=int(lost.sum()),gain=int(gain.sum()),
                    retained=int((packed[j]['correct']&q['correct']).sum()),
                    strict_lost=int((strict&lost).sum()),strict_gain=int((strict&gain).sum()),
                    formerly_early_now_correct=int((packed[j]['near']&gain).sum()),
                    early=int((lost&q['near']).sum()),
                    far=int((lost&q['far']).sum()),thin=int((lost&q['thin']).sum()),early_no_vehicle=int((lost&q['clean_static']).sum()))
            return data
        total=combine(raw)
        for n in NAMES:
            assert total[n]['early']==rec['summary'][label]['by_method'][n]['early_supported']
        stats[label]=dict(total=total,rows={i:combine([u]) for u in raw for i in [u[0]]})
    return dict(labels=list(NAMES),source=sha(__file__),groups=stats,figures=items,
       early='Predicted deletion alpha >= .5 and Z shallower than time-separated repeated road support by > .15+.025Z m.',
       early_no_vehicle='Early in the deletion and static-only passes, other vehicle mass under .1.',
       scope='Road witnesses projected from other training times. No post-edit image truth.')
