"""CPU-only tests. Synthetic occupancy and prune assignments are never experiment results."""
import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import inspect_capacity as a


def expected_error(fn,text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError('bad input was not rejected: '+text)


def synthetic(arm):
    history=a.reference(arm)
    top=copy.deepcopy(history['reference'])
    size=uid=seed=sum(top[600]['before'])
    digest='init'
    by_owner=top[600]['before']
    rows=[]
    for step in [1]+list(range(100,2001,100)):
        r=dict(step=step,cap=835015,before=size,after=size,collecting=size<835015,event=step in top,
               next_uid=uid,denom_after=0)
        rows.append(r)
        if not r['event']:
            continue
        t=top[step]
        actors=t['actors']
        def zeros():
            return {k:[0]*len(actors) for k in a.TYPES}
        issued,kept= zeros(),zeros()
        pruned={k:zeros() for k in a.REASONS}
        split,native,cap=pruned.values()
        for i,b in enumerate(t['before']):
            c,s=t['clone'][i], t['split'][i]
            issued['clone'][i]=c
            issued['split_children'][i]=2*s
            split['old'][i]=s
            loss=b+c+s-t['before_cap'][i]
            native['clone'][i]=min(c,loss)
            native['split_children'][i]=loss-min(c,loss)
            kept['old'][i]=b-s
            kept['clone'][i]=c-native['clone'][i]
            kept['split_children'][i]=2*s-native['split_children'][i]
        # Deliberately clear the weakest actor first. Reserve a few losses from new rows too.
        over=max(0,sum(t['before_cap'])-r['cap'])
        if over:
            order=sorted(range(len(actors)),key=t['before_cap'].__getitem__)
            for kind,excess in [('clone',13),('old',over-13)]:
                for i in order:
                    d=min(kept[kind][i],excess)
                    kept[kind][i]-=d
                    cap[kind][i]+=d
                    excess-=d
                    if not excess:break
                assert not excess
        t['after']=[sum(v) for v in zip(*kept.values())]
        new=sum(t['after'])-sum(kept['old'])
        size=sum(t['after'])
        by_owner=[min(n,m) for n,m in zip(by_owner,kept['old'])]
        seed=sum(by_owner)
        previous=sum(kept['old'])-seed
        births={0:seed,step:new}
        if previous:
            births[600]=previous

        end=uid+sum(issued['clone'])+sum(issued['split_children'])
        r.update(actors=actors,qualified=t['qualified'],pruned=pruned,proposed=issued,retained=kept,
                 uid_before=digest,uid_after=str(step),next_uid_before=uid,next_uid_after=end,
                 next_uid=end,first_split_uid=uid+sum(issued['clone']),surviving_new=new,
                 surviving_by_birth=births,after=size,denominator=0,contributing=0,
                 confidence_rejected=0)
        digest,uid=str(step),end
    return history,rows,top


def write(path,name,data):
    p=path/name
    if p.suffix=='.jsonl':
        p.write_text(''.join(json.dumps(r)+'\n' for r in data))
    else:
        p.write_text(json.dumps(data))


def mock(arm, folder):
    src,rows,top=synthetic(arm)
    folder.mkdir()
    if arm=='B1+B2':
        write(folder,'actor_scale.json',{})
    write(folder,'effective_protocol.json',dict(phase='smoke',start_step=0))
    write(folder,'finished.json',dict(status='TRAIN_CHECKPOINT_COMPLETE',step=2000,counters={'smoke':True}))
    write(folder,'capacity.jsonl',rows)
    write(folder,'topology.jsonl',list(top.values()))
    stage=a.load_stage(folder)
    d=a.evaluate(arm,[stage],src)
    assert d['origin']=='engineering' and not d['formal'] and d['complete']
    assert all(x['matched_counts'] for x in d['prefix_counts'])
    assert d['observed_first_overflow_in_input']['step']==src['historical_projection']['step']
    assert set(d['observed_minus_projected'].values())=={0}
    assert any(e['actor']=='a18' and e['last_removal']=='capacity_prune' for e in d['erased'])
    assert sum(v['cap_new'] for v in d['actors'].values())==13
    assert d['actors']['a18']['seed_bounds']==[0,0]
    assert sum(v['after'] for v in d['actors'].values())==835015
    # An upstream count mismatch must be reported, not silently propagated.
    altered=copy.deepcopy(src)
    altered['reference'][600]['before_cap'][1]+=1
    prefix=a.evaluate(arm,[stage],altered)['prefix_counts']
    assert len(prefix)==1 and prefix[0]['pre_cap_difference']==-1 and not prefix[0]['matched_counts']
    # Actor columns may be ordered differently in one input.
    m=copy.deepcopy(stage)
    for t in m[2].values():
        for v in t.values():
            if isinstance(v,list):v.reverse()
    assert a.evaluate(arm,[m],src)==d
    # Bad accounting and non-contiguous logs must fail.
    bad=copy.deepcopy(stage)
    next(r for r in bad[1] if r['event'])['retained']['old'][0]+=1
    expected_error(lambda:a.evaluate(arm,[bad],src),'row conservation')
    expected_error(lambda:a.evaluate(arm,[stage,stage],src),'overlapping')
    m=copy.deepcopy(stage)
    m[0]['origin']='formal'
    expected_error(lambda:a.evaluate(arm,[stage,m],src),'cannot be mixed')
    if arm=='B2':
        last=copy.deepcopy(stage)
        next(r for r in last[1] if r['step']==700)['uid_before']='corrupt'
        expected_error(lambda:a.evaluate(arm,[last],src),'UID continuity')
    # A continuation at saturation has no topology.jsonl.
    follow=folder/'part'
    follow.mkdir()
    write(follow,'effective_protocol.json',dict(phase='formal',start_step=2000))
    write(follow,'request_z.json',dict(kind='smoke'))
    write(follow,'finished.json',dict(status='TRAIN_CHECKPOINT_COMPLETE',step=2100,counters={'smoke':False}))
    write(follow,'capacity.jsonl',[dict(rows[-1],step=s) for s in (2001,2100)])
    output=folder/'cpu.json'
    with patch('builtins.print'),patch.object(sys,'argv',
            ['inspect_capacity.py','--arm',arm,'--out',str(output),str(folder),str(follow)]):
        a.main()
    assert json.loads(output.read_bytes())['origin']=='engineering'
    # Test internal formal routing only, without writing a formal result.
    m=copy.deepcopy(stage)
    m[0].update(origin='formal',kind='warmup',phase='warmup')
    assert a.evaluate(arm,[m],src)['formal']
    m[0]['actor_scale']=not m[0]['actor_scale']
    expected_error(lambda:a.evaluate(arm,[m],src),'wrong actor initialization')


def native():
    """Run the actual CPU fixture using the existing staged loggers in memory."""
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.path.insert(0,str(a.HERE.parents[1]/'s1_vehicle_knn_20261229'/'future'))
    import test_staged as t
    t.main()
    logs=t.logs
    events=[v for v in logs['capacity.jsonl'] if v['event']]
    assert len(events)==len(logs['topology.jsonl'])==8
    for r,top in zip(events,logs['topology.jsonl']):
        actors,counts=a.by_actor(r,top)
        assert sum(v['after'] for v in actors.values())==r['after']
        assert counts['old_kept']+counts['new_kept']==r['after']
    assert a.by_actor(events[1],logs['topology.jsonl'][1])[1]['cap_old']==6
    print('Native CPU fixture: 8 capacity/topology record pairs passed')


if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('--native',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(dir=a.HERE) as tmp:
        for arm in ('B2','B1+B2'):
            mock(arm, Path(tmp)/arm)
    print('Synthetic CPU fixture: both arms, mismatched prefix, UID, reordered labels, invalid counts and restarts passed')
    if args.native:
        native()
