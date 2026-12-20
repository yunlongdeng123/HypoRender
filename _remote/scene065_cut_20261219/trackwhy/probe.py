"""Trace UniAD query retention, motion and occupancy. No actuator feedback.
By default this performs only CPU data and code preflight, not model inference.
"""
import argparse
import ast
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from audit_cases import D,J,U,WEIGHT,read,sha,world,classify,positions,pack_xy,write

M=U/'repo/projects/mmdet3d_plugin'
TRACKER=M/'uniad/dense_heads/track_head_plugin/tracker.py'
FILES=[TRACKER,M/'uniad/detectors/uniad_track.py',M/'uniad/dense_heads/track_head.py',
       M/'uniad/dense_heads/track_head_plugin/modules.py', M/'core/bbox/coders/detr3d_track_coder.py',
       M/'uniad/dense_heads/occ_head.py',M/'uniad/dense_heads/motion_head.py',
       U/'repo/projects/configs/stage2_e2e/base_e2e.py', U/'pose101.py',U/'pose.py',
       U/'serve.py',U/'audit_pose.py',D/'audit_cases.py',Path(__file__),D/'gpu.sh']
DIFF='diff115/L1'
ARMS={
    # name -> (source episode, last tick, raw ticks replacing ReCam with cleaned RGB,
    #          thresholds for retaining IDs and for forwarding a query at raw075 onward)
    'recam':(DIFF,95,[],.35,.35),
    'keep':(DIFF,95,[],.12,.35),
    'forward':(DIFF,95,[],.12,.12),
    'off_current':(DIFF,75,[75],.35,.35),
    'off_past':(DIFF,75,[60,65,70],.35,.35),
    'off_both':(DIFF,75,[60,65,70,75],.35,.35),
    'native':('native115/L1',95,[],.35,.35),
    'clean':('clean115/L1',95,[],.35,.35),
    'base':('native115/base',95,[],.35,.35),
    'intent':('native115/L3',95,[],.35,.35),
    'native_gate':('gate115/L1',95,[],.12,.12),
}
PHASES={'exact':['recam'],'gate':['keep','forward'],'pixels':['off_current','off_past','off_both'],
        'cases':['native','clean','base','intent','native_gate']}

def scan():
    metadata={}
    for p in FILES:
        if p.suffix=='.py': ast.parse(p.read_text())
        metadata[str(p.relative_to(J))]=sha(p)
    return metadata

def test_update():
    """Exercise the pinned tracker's unmodified update method with CPU arrays."""
    tree=ast.parse(TRACKER.read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RuntimeTrackerBase']
    ns={'Instances':object}
    exec(compile(tree,str(TRACKER),'exec'),ns)
    tracker=ns['RuntimeTrackerBase'](.4,.35,5)
    rows=read(U/'track_L1.json')['steps']
    inst=SimpleNamespace(scores=np.array([0.]),obj_idxes=np.array([0]),disappear_time=np.array([0]))
    class One:
        def __len__(self):return 1
    q=One()
    q.__dict__.update(vars(inst))
    replay=[]
    for r in rows[12:18]:
        best=r['best']
        q.scores[0]=best['score']
        assert q.obj_idxes[0]==best['before']
        tracker.update(q)
        assert q.obj_idxes[0]==best['after'] and q.disappear_time[0]==best['sleep']
        assert bool(q.obj_idxes[0]>=0 and q.scores[0]>=.35)==best['active']
        replay.append([r['raw'],int(q.obj_idxes[0]),int(q.disappear_time[0])])
    assert replay[-1]==[85,-1,5]
    return replay

def branch_settings(name,i):
    episode,stop,absent,keep,active=ARMS[name]
    if i<75 and name!='native_gate':
        keep=active=.35
    recam=episode==DIFF and i>=60 and i not in absent
    return recam,keep,active

def ego_box_grid(scene,r):
    i=r['raw']
    T=scene.rear(i,r['actors']['ego'])
    xy=positions(scene,r)['a17']
    angle=r['actors']['a17'][2]
    R=world.rot(angle).T@T[:2,:2]@np.array([[0.,1.],[-1.,0.]])
    half=np.array(scene.dims[i]['a17'][:2])*.5
    g=np.arange(200)*.5-49.75
    grid=np.stack(np.meshgrid(g,g),axis=-1)
    return (abs((grid-xy)@np.linalg.inv(R))<=half).all(axis=-1)

def summarize_occ(scene,r,storage):
    region=ego_box_grid(scene,r)
    assert region.any()
    if not storage.get('ids'):
        return dict(cells=int(region.sum()),hit=0,peak=0.,instances=[])
    weighted=storage['weighted'][:,region]
    unweighted=storage['plain'][:,region]
    merged=weighted.max(axis=0)
    instances=[]
    for j,ident in enumerate(storage['ids']):
        instances.append(dict(id=int(ident),peak=float(weighted[j].max()),
                    hit=int((weighted[j]>.1).sum()),unweighted_hit=int((unweighted[j]>.1).sum())))
    return dict(cells=int(region.sum()),hit=int((merged>.1).sum()),peak=float(merged.max()),instances=instances)

def preflight():
    current=scan()
    audit=read(D/'audit.json')
    assert audit['model']==WEIGHT and audit['sha256']['code']==sha(D/'audit_cases.py')
    assert current['uniad/repo/projects/configs/stage2_e2e/base_e2e.py']=='da05b3fe7d929fbd7e48dd85dbda9fa2278181a52cfbe411b60e570bae2b9d2c'
    sc=world.Scene()
    digest=hashlib.sha256()
    with (U/'u101.pth').open('rb') as ck:
        for block in iter(lambda:ck.read(1<<20),b''): digest.update(block)
    assert digest.hexdigest()==WEIGHT
    assert (U/'venv/bin/python').is_file()
    source=J/'work/diff115/paired_replay/matched.json'
    assert audit['sha256']['paired']==sha(source)
    pair=read(source)
    inputs={}
    for arm,(key,last,*_) in ARMS.items():
        root=J/'work'/key
        assert audit['cases'][key]['source']==sha(root/'rollout.json')
        seq=read(root/'rollout.json')['states']
        rows=[]
        for i in range(0,last+1,5):
            front,keep,active=branch_settings(arm,i)
            r=seq[i]
            f=root/('raw%03d'%i)
            img=read(f/'sensor.json')
            assert r['actors']==img['actors']
            if front: assert sha(f/'recam.png')==r['uniad']['diffused_front']
            for k,v in img['views'].items():
                assert sha(Path(v['path']))==v['sha256']
            expected=r['uniad']['bgr_sha256']
            if key==DIFF and not front:expected=pair['arms']['off'][i//5]['rgb']
            rows.append(dict(raw=i,recam=front,keep=keep,active=active,bgr=expected))
        inputs[arm]=rows
    # Frozen 2x2 history/current RGB ablation. Every cell uses one calibrated pose.
    for arm in PHASES['pixels']:
        for j in range(12): assert inputs[arm][j]==inputs['recam'][j]
    assert inputs['off_both'][:15]==inputs['off_past'][:15]
    assert inputs['off_current'][:15]==inputs['recam'][:15]
    assert inputs['off_current'][15]==inputs['off_both'][15]
    assert inputs['off_past'][15]==inputs['recam'][15]
    for arm in PHASES['gate']:
        assert inputs[arm][:15]==inputs['recam'][:15]
        assert [t['bgr'] for t in inputs[arm]]==[t['bgr'] for t in inputs['recam']]
    seq=read(J/'work/diff115/L1/rollout.json')['states']
    for i in range(0,96,5):
        with np.load(J/'occ'/f'diff115_{i:03d}.npz') as z:
            score=z['scores'][0]
        # Archived maps hold a maximum over queries, so this tests only the reduction
        # and geometry. Instance attribution is deliberately reserved for GPU replay.
        occ=summarize_occ(sc,seq[i],dict(weighted=score[None],plain=score[None],ids=[-1]))
        ref=audit['cases'][DIFF]['steps'][i//5]['occ']
        assert occ['hit']==ref['hit'][0] and occ['cells']==ref['total'][0]
        assert abs(occ['peak']-ref['peak'][0])<1e-6
    replay=test_update()
    receipt=dict(mode='CPU preflight',new_model_calls=0,weights=WEIGHT,files=current,
        audit=sha(D/'audit.json'),tracker_reproduced=replay,merged_occ_test=20,inputs=inputs,
        phases=PHASES,planned_forwards={k:sum(len(inputs[n]) for n in names) for k,names in PHASES.items()})
    write(D/'preflight.json',receipt)
    print('Preflight OK',receipt['planned_forwards'],flush=True)

def cpu(x):
    return x.detach().cpu().numpy().copy()

def install(mod):
    from projects.mmdet3d_plugin.core.bbox.util import denormalize_bbox
    tracker=mod.track_base
    assert not mod.training and (tracker.score_thresh,tracker.filter_score_thresh,tracker.miss_tolerance)==(.4,.35,5)
    assert not mod.bbox_coder.with_nms and mod.bbox_coder.max_num==300 and mod.bbox_coder.score_threshold==0.
    assert mod.occ_head.test_with_track_score and mod.occ_head.test_seg_thresh==.1
    update0=tracker.update
    select0=mod.select_active_track_query
    motion0=mod.motion_head.forward_test
    occ0=mod.occ_head.forward_test
    st={}
    def update(t,*a,**k):
        st.update(pre=cpu(t.obj_idxes),score=cpu(t.scores),labels=cpu(t.pred_logits.argmax(-1)),
                  prob=cpu(t.pred_logits.sigmoid()),box=cpu(denormalize_bbox(t.pred_boxes,mod.bbox_coder.pc_range)))
        assert np.isfinite(st['prob']).all() and np.isfinite(st['box']).all()
        tracker.filter_score_thresh=st['keep']
        try:y=update0(t,*a,**k)
        finally:tracker.filter_score_thresh=st['active']
        st.update(post=cpu(t.obj_idxes),miss=cpu(t.disappear_time))
        return y
    def select(t,index,*a,**k):
        chosen=cpu(index)
        assert np.array_equal(chosen,(st['post']>=0)&(st['score']>=st['active']))
        ret=select0(t,index,*a,**k)
        q=np.flatnonzero(chosen)[cpu(ret['bbox_index'])]
        st.update(eligible=chosen,topk=q,kept=q[cpu(ret['mask'])])
        return ret
    def motion(*a,**k):
        t=k['outs_track']
        st['ids']=t['track_ids'].tolist()
        assert st['ids']==st['post'][st['kept']].tolist()
        st['scores']=t['scores_3d'].tolist()
        y=motion0(*a,**k)
        assert y[1]['track_scores'][0].tolist()==st['scores']
        return y
    def occ(*a,**k):
        y=occ0(*a,**k)
        st['weighted']=cpu(y['pred_ins_sigmoid'][0,:,0])
        st['plain']=cpu(y['pred_ins_logits'][0,:,0].sigmoid())
        assert np.allclose(st['weighted'],st['plain']*np.asarray(st['scores'])[:,None,None],atol=1e-5)
        assert np.array_equal(st['weighted'].max(0)>.1,cpu(y['seg_out'][0,0,0]))
        return y
    tracker.update=update
    mod.select_active_track_query=select
    mod.motion_head.forward_test=motion
    mod.occ_head.forward_test=occ
    return st

def analyze(sc,r,out,st):
    gt=positions(sc,r)['a17']
    dist=np.linalg.norm(st['box'][:,:2]-gt,axis=-1)
    selected=np.where((st['pre']==0)|(st['post']==0))[0]
    def info(j):
        if st['post'][j]<0:
            reason='removed' if st['pre'][j]>=0 else 'not_initialized'
        elif not st['eligible'][j]:reason='below_active_threshold'
        elif j not in st['topk']:reason='outside_topk'
        elif j not in st['kept']:reason='decode_filter'
        else:reason='forwarded'
        return dict(query=int(j),pre=int(st['pre'][j]),post=int(st['post'][j]),miss=int(st['miss'][j]),
                    score=float(st['score'][j]),car=float(st['prob'][j,0]),label=int(st['labels'][j]),
                    xy=pack_xy(st['box'][j,:2]),error_m=float(dist[j]),reason=reason)
    close=np.flatnonzero((st['pre']!=-2)&(dist<=2.5))
    best=info(close[st['score'][close].argmax()]) if len(close) else None
    assert len(selected)<=1
    assert st['ids']==[x['id'] for x in out['tracks']]
    return dict(raw=r['raw'],bgr=out['bgr_sha256'],keep=st['keep'],active=st['active'],motion_ids=st['ids'],
                id0=info(selected[0]) if len(selected) else None,best_within_2p5=best,
                emitted=classify(sc,dict(r,uniad=out)),occ=summarize_occ(sc,r,st),plan=out['plan'])

def gpu(phase):
    pre=read(D/'preflight.json')
    assert scan()==pre['files'] and pre['audit']==sha(D/'audit.json')
    if phase!='exact':
        control=read(D/'gpu_recam.json')
        assert control['preflight']==sha(D/'preflight.json') and control['verified_steps']==20
    audit=read(D/'audit.json')
    sc=world.Scene()
    sys.path.insert(0,str(U))
    import serve,pose101,torch
    from audit_pose import rows
    torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory)
    pose101.activate()
    agent=serve.Agent()
    st=install(agent.model.module)
    for arm in PHASES[phase]:
        case,stop,_,_,_=ARMS[arm]
        root=J/'work'/case
        assert audit['cases'][case]['source']==sha(root/'rollout.json')
        init=read(root/'driver.json')
        reset=agent.reset(init['token'])
        assert all(init[k]==v for k,v in reset.items()) and reset['weight']==WEIGHT
        steps=[];verified=0
        for r,q in rows(sc,root):
            i=q['raw']
            if i>stop:break
            item=pre['inputs'][arm][i//5]
            assert item['raw']==i
            if item['recam']:q['views']['front']['path']=str(root/('raw%03d'%i)/'recam.png')
            st.clear()
            st.update(keep=item['keep'],active=item['active'])
            out=agent.run(q)
            assert out['bgr_sha256']==item['bgr']
            t=analyze(sc,r,out,st)
            if arm not in PHASES['gate']+PHASES['pixels'] or i<60 or (i<75 and arm!='off_past' and arm!='off_both'):
                assert out['tracks']==r['uniad']['tracks'] and out['plan']==r['plan']
                base=audit['cases'][case]['steps'][i//5]
                if 'occ' in base:
                    assert t['occ']['hit']==base['occ']['hit'][0]
                    assert abs(t['occ']['peak']-base['occ']['peak'][0])<1e-6
                verified+=1
            steps.append(t)
            if i>=60:print('TRACK',arm,i,t['id0'],t['occ']['hit'],flush=True)
        assert len(steps)==len(pre['inputs'][arm])
        write(D/f'gpu_{arm}.json',dict(preflight=sha(D/'preflight.json'),source=sha(root/'rollout.json'),
            fixed_states=True,closed_loop=False,applied_actions=0,model=WEIGHT,peak_MiB=out['reserved_MiB'],
            arm=arm,verified_steps=verified,steps=steps))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',choices=list(PHASES))
    args=ap.parse_args()
    if args.gpu:gpu(args.gpu)
    else:preflight()
