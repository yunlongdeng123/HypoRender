"""Account for old and new rows at the final dynamic densification event with UID bounds."""
from pathlib import Path
import json,sys,os
import usage as u
from usage import B,J,B12,J12,seed,np,read,sha
def inspect(root,stage,end):
    t=root/stage
    p=t/'topology.jsonl'
    log=[json.loads(s) for s in p.read_text().splitlines() if json.loads(s)['step']<=end]
    state,h,_=seed.load_state(t/f'complete_{end:06d}.pt')
    uid=state['unique_rows']['dynamic']['uid'].numpy().ravel()
    tags=state['dynamic'][18].cpu().numpy().ravel()
    start=sum(log[0]['before'])
    assert start==672078 and len(uid)==u.CAP and len(set(log[0]['actors']))==16
    assert state['counters']['smoke']==(stage=='test_R')
    nxt=start
    events=[]
    for row in log:
        prev=nxt
        nxt+=sum(row['clone'])+2*sum(row['split'])
        events.append(dict(step=row['step'],before=sum(row['before']),proposals=sum(row['qualified']),
            created=nxt-prev,over_cap=sum(row['before_cap'])-sum(row['after']),remaining=u.CAP-sum(row['after']),
            post=sum(row['after']),still_at_checkpoint=int(((uid>=prev)&(uid<nxt)).sum())))
    assert all(r['over_cap']==0 for r in events[:-1])
    assert nxt==int(state['unique_rows']['dynamic']['next_uid'])
    assert log[-1]['step']<end and sorted(np.unique(tags))==[int(t[1:])+1 for t,n in zip(row['actors'],row['after']) if n]
    actors={}
    for k,label in enumerate(row['actors']):
        m=tags==(int(label[1:])+1)
        final=int(m.sum())
        assert final==row['after'][k]
        offered=row['clone'][k]+2*row['split'][k]
        latest=int((m&(uid>=prev)).sum())
        cut=row['before_cap'][k]-final
        # Native birth gate and opacity pruning can also remove new rows before the global trim.
        lower=max(0,cut-(offered-latest))
        upper=min(cut,row['before'][k]-(final-latest))
        assert 0<=lower<=upper<=cut
        actors[label]=dict(seed=log[0]['before'][k],surviving_seeds=int((m&(uid<start)).sum()),
            latest_created=offered,latest_kept=latest,old_trim_min=lower,old_trim_max=upper,
            trim=cut,final=final)
    actors['all']={k:sum(q[k] for q in actors.values()) for k in actors['a3']}
    assert actors['all']['trim']==events[-1]['over_cap']
    return dict(events=events,actors=actors,checkpoint=h,log=sha(p))
def main():
    smoke=sys.argv[1:] == ['smoke']
    tag='test_R' if smoke else 'formal_R'
    end=1200 if smoke else 2000
    data={'step':end,'formal':not smoke,'source':sha(Path(__file__)),
        'formula':'Old means present immediately before the last event. Lower bound = max(0,trim-(proposals including both split children - surviving latest)). Upper bound = min(trim,previous rows missing). Bounds computed per vehicle, summed.'}
    for k,base in [('L05',J12),('K05',J)]:
        root=base/('test' if smoke else k)/'job'
        c=data[k]=inspect(root,tag,end)
        print(k,c['events'][-1],c['actors']['all'])
    u.write(B/f'pressure_{end}.json',data)
if __name__=='__main__':main()
