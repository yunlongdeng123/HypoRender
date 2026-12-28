"""Scene 065 B3. Replay B0 count logging on CPU. No rendering, training or held-out data.
Run drivingeditor/bin/python -Bu allocation.py. The only product is allocation.json.
The count functions below also serve as the specification for a live actor-only intervention.
"""
import os
import sys
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
os.nice(15)
if hasattr(os,'sched_getaffinity'):
    allowed=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{allowed[-1]})
import hashlib
import json
import gzip
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WS=Path('/root/autodl-tmp/_wsjob')
B0=HERE.parents[1]/'s1_vehicle_lr_20261228'
RUN=WS/B0.name/'L05/job/formal_R'
RT=WS/'s1_h35_20261227/coord/D/runtime'
CAP=997952
THRESH=.000085
CHECKPOINT='0ae33eab669a3ae76f5e2116f972d74d8bccaa8999cd79ae6be4690e4e6f5f56'
PINS={
    RUN/'topology.jsonl':'61b1e2962afee7bf396fba26f19c3c034753ae3b921ed4e5793325c4ec8de540',
    RUN/'steps.jsonl':'fd86af20a52441735cdec4c5b4bbde37e0861c7a0826d0a83462002e73920807',
    RUN/'loaded_protocol.json':'98972472e701165c38245b71ac4f046f2963423b1d77c48e299bf24410d3efc9',
    RUN/'confidence_receipt.json':'4392f496349fe82d810773567ee132dd211723688388955062b00ed4cbb6984c',
    B0/'position_lr.py':'b4840c839142bfc2ef234d159f7be6db86790e06682793c6014c00822c68a9a5',
    RT/'config_C.json':'d3c5a3399a306599a0786ff35ed9ccfa81da50a2abd4fb02996b0d931dc73578',
    RT/'code/train.py':'2e383fc1607911374c7ebd74f38a81adc0e88fe9b408b42c64ba7b2bdca9b4a7',
    RT/'base_code/train_pair.py':'013ddd85226612776784aab41d8f4ade845a44598ac786d0b6ddeed1b8ba8326',
    RT/'base_code/confidence.py':'7abf13e934c39325e5feda5362b0cd9c977b1bf5870765e9fbcf14f12cf6d761',
    RT/'engine/scene/gaussian_model.py':'2ed13aaf4879b5520901321fa81ac7b238eef7b6acd3793b9c283996abeb47f6',
}


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def vec(a):
    return np.asarray(a,dtype=np.int64)


def total(x):
    return int(np.sum(x))


def clone_credit(delta,split):
    # Each binary spatial split removes one parent and adds at most two children.
    # delta = accepted clones + surviving split children - split parents - other old-row losses.
    # Therefore max(0, delta - split) cannot exceed surviving new clones.
    return np.maximum(0,vec(delta)-vec(split))


def ceilings(seed,q,cap=CAP):
    """All slots open from the start. Overlapping ceilings, no reserved pool."""
    seed,q=vec(seed),vec(q)
    assert len(q)==len(seed) and np.all(seed>0) and np.all(q>=0)
    budget=cap-total(seed)
    assert budget>=0
    w=np.sqrt(q/seed)
    share=w/w.sum() if w.sum() else np.full(len(seed),1./len(seed))
    return np.ceil(budget*(1./len(seed)+share)).astype(np.int64)


def admission(seed,before,pre_cap,splits,limits):
    """Counts only, after native admission/pruning, before the unchanged global fallback."""
    seed,before,pre_cap,splits,limits=map(vec,(seed,before,pre_cap,splits,limits))
    # Never undo an existing row or split. Do not charge replacements as net growth.
    removable=clone_credit(pre_cap-before,splits)
    return np.minimum(removable,np.maximum(pre_cap-seed-limits,0))


def reject_new_clones(live_uid,actor_index,first_uid,clone_grad,clone_denom,remove):
    """CPU reference. Arrays indexed by UID-first_uid follow the native clone append order.
    Keep strongest mean training screen gradients first, then observations and smaller UID.
    Never select split children or a pre-existing row. No changes to training thresholds.
    """
    live_uid,actor_index,remove=map(vec,(live_uid,actor_index,remove))
    grad=np.asarray(clone_grad,dtype=np.float64)
    denom=vec(clone_denom)
    assert len(grad)==len(denom) and np.isfinite(grad).all() and np.all(denom>0)
    assert np.all(grad>=np.float32(THRESH)) and len(live_uid)==len(actor_index)
    assert np.all(remove>=0) and np.all((actor_index>=0)&(actor_index<len(remove)))
    idx=live_uid-first_uid
    fresh=(idx>=0)&(idx<len(grad))
    reject=np.zeros(len(live_uid),bool)
    for k,n in enumerate(remove):
        if not n:continue
        rows=np.flatnonzero(fresh&(actor_index==k))
        assert len(rows)>=n
        j=idx[rows]
        order=np.lexsort((j,-denom[j],-grad[j]))
        reject[rows[order[-n:]]]=True
    assert not np.any(reject&~fresh) and total(reject)==total(remove)
    return reject


def tests():
    # Three eligible children, one missing vetoed child, two incumbents and one split row.
    ids=[1,10,11,13,14,7]
    m=reject_new_clones(ids,[0]*6,10,[.002,.003,.009,.002],[4,2,1,3],[1])
    assert vec(ids)[m].tolist()==[13]
    m=reject_new_clones(ids,[0,1,1,1,0,0],10,[.002]*4,[4]*4,[0,2])
    assert vec(ids)[m].tolist()==[11,13]
    assert admission([10,5],[11,5],[15,7],[1,0],[1,20]).tolist()==[3,0]
    assert ceilings([1,3],[0,0],24).tolist()==[20,20]


def inputs():
    assert __debug__ and all(sha(k)==v for k,v in PINS.items())
    cfg=load(RT/'config_C.json')
    assert cfg['densify_grad_threshold']*.5==THRESH and cfg['ablation_densify_confidence']==.55
    assert cfg['thresh_opa_prune']==.005 and cfg['dynamic_densify_until_num_points']-2048==CAP
    assert 'dynamic_densify_until_num_points=1000000-2048' in (RT/'code/train.py').read_text()
    confidence=load(RUN/'confidence_receipt.json')
    protocol=load(RUN/'loaded_protocol.json')
    assert confidence['heldout_frames_used']==0 and confidence['observations']==480
    assert confidence['frames']==protocol['train_raws']==[i for i in range(199) if i%5!=4]
    rows=[json.loads(s) for s in (RUN/'topology.jsonl').read_text().splitlines()]
    assert [x['step'] for x in rows]==[600,700,800,900]
    names=rows[0]['actors']
    seed=vec([protocol['actor_seed_counts'][str(1+int(a[1:]))] for a in names])
    assert len(names)==16 and total(seed)==672078
    live=seed
    expected={}
    rejected=0
    for e in rows:
        assert names==e['actors'] and np.array_equal(live,e['before'])
        assert np.array_equal(vec(e['qualified']),vec(e['clone'])+e['split'])
        assert total(live)==e['n']
        delta=vec(e['before_cap'])-live
        q=clone_credit(delta,e['split'])
        assert np.all(q<=e['clone'])
        veto=e['rejected_total']-rejected
        other=total(e['qualified'])-total(delta)-veto
        assert other>=0 and veto>=0
        rejected=e['rejected_total']
        live=vec(e['after'])
        assert np.all(live<=e['before_cap']) and total(live)==min(CAP,total(e['before_cap']))
        expected[e['step']]=total(live)
    draws=set()
    points=total(seed)
    for i,line in enumerate((RUN/'steps.jsonl').read_text().splitlines(),1):
        s=json.loads(line)
        assert s['step']==i and s['raw']%5!=4 and np.isfinite(s['loss'])
        draws.add((s['raw'],s['camera_name']))
        points=expected.get(i,points)
        assert points==s['dynamic_points']
    assert len(draws)==480 and i==2000 and points==CAP
    return rows,names,seed


def replay(rows,names,seed,raw=False):
    # The only policy input beyond the seed sizes is the first formal training event.
    first=rows[0]
    q=vec(first['clone']) if raw else clone_credit(vec(first['before_cap'])-seed,first['split'])
    lim=ceilings(seed,q)
    live=seed.copy()
    events=[]
    diverged=False
    for e in rows:
        # After divergence these deltas are held fixed as a sensitivity calculation only.
        delta=vec(e['before_cap'])-e['before']
        incoming=live+delta
        drop=admission(seed,live,incoming,e['split'],lim)
        assert np.all(drop<=e['clone'])
        out=incoming-drop
        # The global fallback is not needed on the two replay paths. Never infer actor
        # rankings for an overflow event if the B0 pre-cap state has changed.
        if total(out)>CAP:
            if np.array_equal(incoming,e['before_cap']) and not total(drop):out=vec(e['after'])
            else:raise RuntimeError('Global fallback needs actual row opacities')
        status='frozen_B0_requests_only' if diverged else ('first_change_counts' if total(drop) else 'same_as_B0')
        events.append(dict(step=e['step'],status=status,b0_total=total(e['after']),
            before=total(live),before_actor_limit=total(incoming),refused=total(drop),
            after=total(out),free=CAP-total(out),actor_refused=drop.tolist(),actor_live=out.tolist(),
            split_or_replacement_overhang=np.maximum(out-seed-lim,0).tolist()))
        diverged=diverged or bool(total(drop))
        live=out
    return dict(input='raw_clone_pre_confidence' if raw else 'lower_bound_after_confidence',
                q=q.tolist(),q_total=total(q),ceilings=lim.tolist(),sum_ceilings=total(lim),
                events=events,first_changed=next(x['step'] for x in events if x['refused']))


def audit_uids(rows,names,seed):
    # Independent historical audit only. No post-600 event or checkpoint is a quota input.
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    ck=RUN/'complete_002000.pt'
    receipt=load(ck.with_suffix('.pt.json'))
    assert ck.stat().st_size==receipt['bytes'] and sha(ck)==receipt['sha256']==CHECKPOINT
    with ck.open('rb') as f:compressed=f.read(2)==b'\x1f\x8b'
    with (gzip.open(ck,'rb') if compressed else ck.open('rb')) as fp:
        d=torch.load(fp,map_location='cpu',weights_only=False)
    assert d['step']==2000 and not d['counters']['smoke'] and not torch.cuda.is_initialized()
    uid=d['unique_rows']['dynamic']['uid'].numpy().ravel().copy()
    birth=d['local']['dynamic']['birth'].numpy().ravel().copy()
    actor=d['dynamic'][18].numpy().ravel().copy()
    uid_next=int(d['unique_rows']['dynamic']['next_uid'])
    del d
    ids=[int(a[1:])+1 for a in names]
    def counts(k):
        return np.bincount(actor[k],minlength=max(ids)+1)[ids]
    assert len(np.unique(uid))==len(uid)==CAP and np.array_equal(uid<total(seed),birth==0)
    assert np.array_equal(counts(uid>=0),rows[-1]['after'])
    start=total(seed)
    prev=0
    events=[]
    for e in rows:
        step=e['step']
        split=vec(e['split']);clone=vec(e['clone'])
        mid=start+total(clone)
        end=mid+2*total(split)
        assert np.array_equal(birth==step,(uid>=start)&(uid<end))
        retained=counts((uid>=start)&(uid<mid))
        children=counts((uid>=mid)&(uid<end))
        assert np.all(retained<=clone) and np.all(children<=2*split)
        delta=vec(e['before_cap'])-e['before']
        lower=clone_credit(delta,split)
        veto=e['rejected_total']-prev
        prev=e['rejected_total']
        unsupported=total(e['qualified'])-total(delta)-veto
        upper=np.minimum(clone,delta+split+unsupported)
        assert np.all(retained<=upper)
        # Every confidence veto not consumed by a possible rejected split child is a clone veto.
        veto_clone_min=max(0,veto-total(2*split-children))
        events.append(dict(step=step,qualified=total(e['qualified']),clone=total(clone),split=total(split),
           veto=veto,other_loss=unsupported,net_pre_cap=total(delta),q_floor=total(lower),
           clone_veto_interval=[veto_clone_min,min(veto,total(clone-retained))],
           lower_per_actor=lower.tolist(),clone_alive_2k=retained.tolist(),split_child_alive_2k=children.tolist(),
           clone_alive_total_2k=total(retained),split_child_alive_total_2k=total(children),
           cap_cut=total(e['before_cap'])-total(e['after'])))
        start=end
    assert uid_next==start
    final=events[-1]
    assert final['veto']==0
    born=total(birth==900)
    missing=final['clone']+2*final['split']-born
    # Of these missing rows, 0..other_loss were removed by native non-cap pruning.
    fresh=[max(0,missing-final['other_loss']),missing]
    old=[final['cap_cut']-fresh[1],final['cap_cut']-fresh[0]]
    assert min(old)>=0
    return dict(checkpoint=CHECKPOINT,events=events,next_uid=uid_next,
        final_cap=dict(new_rows_before_pruning=final['clone']+2*final['split'],
            step900_births_retained=born,all_rows_cut=final['cap_cut'],
            cut_from_step900_interval=fresh,cut_from_incumbents_interval=old,
            pure_reordering_max=final['cap_cut'],protected_incumbents_new_swap_max=fresh[1],
            absent_clone_uid_upper=final['clone']-final['clone_alive_total_2k']))


def main():
    tests()
    rows,names,seed=inputs()
    b3=replay(rows,names,seed)
    raw=replay(rows,names,seed,True)
    uid=audit_uids(rows,names,seed)
    assert b3['first_changed']==raw['first_changed']==800
    assert b3['events'][2]['refused']==25289 and b3['events'][3]['free']==50946
    actor={}
    for i,a in enumerate(names):
        actor[a]=dict(seed=int(seed[i]),qualified_clone=rows[0]['clone'][i],first_q=b3['q'][i],
            ceiling=b3['ceilings'][i],b0_new_900=int(rows[-1]['after'][i]-seed[i]),
            b3_refused_800=b3['events'][2]['actor_refused'][i],
            b3_live_800=b3['events'][2]['actor_live'][i],
            conditional_live_900=b3['events'][3]['actor_live'][i],
            conditional_refused_900=b3['events'][3]['actor_refused'][i])
    record=dict(schema='vehicle_actor_budget.v1',scene='065',arm='B3',reference='B0 formal L05',
        source=sha(Path(__file__)),inputs={str(p):h for p,h in PINS.items()},order=names,
        setup=dict(seed=total(seed),global_cap=CAP,net_room=CAP-total(seed),train_views=480,heldout_inputs=0,
            gradient_threshold=THRESH,confidence=.55,min_opacity=.005,interval=100,first=600,
            position_lr_initial=.00016,local_knn=False,stage_release=False,training_updates=0),
        formula='q_i = max(0, before_cap_i - before_i - split_i) at the first formal event only. '
            'C_i = ceil(B/A + B * sqrt(q_i / N_i) / sum_j sqrt(q_j / N_j)). '
            'B = global cap minus seeds. A = number of vehicles. N_i = original seed count. '
            'A zero denominator gives uniform shares. Ceilings overlap and guarantee no allocation. '
            'All global slots are open from step one. Unused room can be requested at the next native event.',
        implementation=[
            'Start B0 only. No change to candidate rules, opacity, confidence, native split, loss, draws, LR or global cap.',
            'Before native densify_and_prune, snapshot accepted-gradient clone parent indices, mean screen gradient, denominator and next UID. '
            'After it returns and before global cap, get the surviving new clones from the UID interval. Exclude split children.',
            'Freeze q and ceilings on that run at the first event. Persist them with ordered seed IDs and a hash in full resume metadata. '
            'Never reuse a smoke quota on a formal run. Compare resumed quota, next UID and selections to uninterrupted replay.',
            'Limit only excess live rows above N_i + C_i, up to the current conservative clone credit. '
            'Keep larger parent gradients first, then more observations and lower UID. Apply model.prune_points once only to those fresh clones. '
            'Keep parents, existing rows, replacements and splits in this operation. Native global fallback remains unchanged.',
            'Log per-actor attempted, vetoed, accepted, refused and retained UID counts, screen gradients and global cuts. '
            'Observe actual cap step, unused capacity and high-contribution coverage in the live run.'],
        caveats=[
            'The threshold clone field is before new-birth confidence validation. q is a post-prune lower bound, not an exact accepted count.',
            'Existing rows and split children are protected from this extra filter only. Normal native pruning still applies. '
            'Screen gradient ranks optimization demand, not transmittance-weighted contribution. Per-row scores were not logged.',
            'Counts are identified only through the first changed event. The 900 row holds B0 per-vehicle net requests fixed. '
            'It cannot predict descendants, gradients, later requests, image quality, time to capacity or causal gains. No 1000+ demand was imputed.',
            'Net ceilings are not hard limits on splits. Protected additions can temporarily exceed them. '
            'The all-row fallback remains a hard global limit. A free slot is not credited to any actor until an eligible birth exists.',
            'The cutoff-only swap upper bound assumes the B0 candidate union and fixed retained incumbents. '
            'The 2K UID audit is retrospective and never selects rows or quotas.'],
        actors=actor,primary=b3,pre_veto_sensitivity=raw,b0_uid_audit=uid)
    text=json.dumps(record,indent=1,allow_nan=False)+'\n'
    target=HERE/'allocation.json'
    if target.exists():assert target.read_text()==text
    else:
        with target.open('x') as f:f.write(text)
    print(target,sha(target),len(text))
    print('first',uid['events'][0])
    print('last',uid['final_cap'])
    print('primary',b3)
    print('raw',raw['events'][2:])
    print('actors',actor)


if __name__=='__main__':main()
