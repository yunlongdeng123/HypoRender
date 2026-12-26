"""Cross-check a candidate and its original same-step continuation, including restored state."""
from launch import *
import numpy as np
from PIL import Image
def summarize(stage='F10'):
    tag=stage[1:]+'k';record=A/'records'/stage
    previous=read(LEGACY/'records/run.json');reference=previous['stages'][tag]
    q=read(G/stage/'job/complete.json')
    original=OLD_RUN/tag/'job/formal_SH';new=G/stage/'job/formal_SH'
    assert sha(original/'steps.jsonl')==reference['log'] and sha(new/'steps.jsonl')==q['log']
    old=rows(original);run=rows(new)
    assert len(old)==len(run)==5000 and trace(old)==trace(run) and reference['draws']==q['draws']
    assert q['sha256']==read(A/'records/archive.json')['archives'][stage]['checkpoint']['sha256']
    assert q['roundtrip']['parent']==q['parent_sha256']
    if tag=='10k':assert q['parent_sha256']==reference['parent_sha256']==PIN
    gate=read(G/'engineering/passed.json')
    assert sha(G/'engineering/passed.json')==q['smoke_sha']
    assert gate['primary']['cuda_s']>=600 and gate['max_loss_difference']<=.002 and gate['max_front_difference']<=.0002
    targets=read(A/'front/targets.json')['rows']
    train=[x for x in run if x['stats'].get('front_target',0)>0]
    for x,y in zip(run,old):
        stats=x['stats'];prev=y['stats']
        expected=targets.get(str(x['raw']),{}).get('retained',0) if x['camera_name']==CAMS[0] else 0
        assert expected==stats.get('front_target',0)
        assert stats.get('surface_target',0)==prev.get('surface_target',0)
        assert stats.get('median_target',0)==prev.get('median_target',0)
        assert x['raw']%5!=4 and math.isfinite(x['loss'])
    audit=next(x for x in train if x['stats'].get('front_free_opacity_grad_l2',0)>0)
    assert audit['stats']['front_disconnected_inputs']==3
    def stats(items):
        n=sum(r['stats']['front_target'] for r in items)
        weighted=lambda k:sum(r['stats'][k]*r['stats']['front_target'] for r in items)/n
        return dict(n=n,active=len(items),mass=weighted('front_free_mass'),loss=weighted('front_free_loss'),
           ge50=sum(r['stats']['front_free_ge50'] for r in items),max_closure=max(r['stats']['front_partition_error'] for r in items))
    blocks=[stats([v for v in train if end-1000<v['step']<=end]) for end in range(q['first']+999,q['last']+1,1000)]
    checks=stats(train)
    assert checks['max_closure']<=5e-5 and checks['n']==q['front_target_sum']
    if stage=='F10':assert checks['n']==47051 and checks['active']==604
    # Compare first and last observation of each supervised raw with identical target positions.
    by_raw={i:[v for v in train if v['raw']==i] for i in sorted({r['raw'] for r in train})}
    anchors={i:[dict(step=x['step'],mass=x['stats']['front_free_mass'],n=x['stats']['front_target']) for x in [l[0],l[-1]]] for i,l in by_raw.items()}
    endpoints=[stats([v[j] for v in by_raw.values()]) for j in [0,-1]]
    reducer=mod('frozen_reduce',LEGACY/'summarize_run.py').reduce
    obs=sorted([reducer(f) for f in (new/'reset').glob('*.json')],key=lambda r:(r['step'],['before','after','end','restore'].index(r['stage'])))
    reset={}
    for s in ([6000,9000] if stage=='F10' else [12000]):
        events=[v for v in obs if s<=v['step']<s+1000]
        assert [v['step']-s for v in events]==[0,0,1,10,50,100,250,500,999]
        assert events[0]['static']==events[1]['static'] and events[1]['max_opacity']<.01001
        reset[str(s)]=dict(reference=previous['reset'][str(s)],trial=events)
    groups=read(record/'road.json')['groups']
    for k,g in groups.items():
        for a in ['accurate','covered']:
            assert obs[-1][k][a]==g['by_method'][stage][a]
            if stage=='F10':assert obs[0][k][a]==g['by_method']['D'][a]
    assert sha(A/'photometry/run.py')==read(A/'photometry'/('visual_'+stage+'.json'))['source']
    save(record/'visual.json',read(A/'photometry'/('visual_'+stage+'.json')))
    save(record/'training.json',dict(new=q,original=reference,gate=gate,active=checks,first_audit=audit,
       trace_matches=5000,paired_targets=anchors,first_last=endpoints,blocks=blocks,resets=reset,code=sha(__file__)))
    figs=G/'figures'/stage
    for i in [69,79,84,94]:
        for j,c in [(1,CAMS[0]),(3,CAMS[2])]:
            path=W/'s1_a3_visibility_20261225/pre'/f'{i:03}_{j}.npz'
            with np.load(path) as f:gt=f['gt']
            group=[]
            key=f'{i:03}_{c}.png'
            for base in [W/'s1_road_fov_20261225/road',D,OLD_RUN/tag,G/stage]:
                app=BASE_W/'appearance/A' if base.name=='road' else base/'appearance'
                native=np.asarray(Image.open(base/'job/holdout/pred'/key))
                fitted=np.asarray(Image.open(app/'pred'/key))
                assert native.shape==gt.shape==fitted.shape==(320,480,3)
                group.append(np.hstack([gt,native,fitted]))
            if i in (79,94):Image.fromarray(np.vstack(group)).save(figs/f'camera{i:03}_{j}.png')
    proof=read(record/'geometry.json')
    assert proof['status']=='PASS' and proof['mode']==stage and not proof['self_test_only']
    for k,h in proof['records'].items():assert sha(record/(k+'.json'))==h,k
    files=[]
    for p in sorted(figs.glob('*.png')):
        with Image.open(p) as im:assert im.size==(1440,1280) and im.mode=='RGB';im.verify()
        digest=sha(p)
        if p.name in proof['figures']:assert proof['figures'][p.name]==digest
        files.append(dict(file=p.name,bytes=p.stat().st_size,sha256=digest))
    assert len(files)==12 and len(proof['figures'])==8
    save(record/'figures.json',files)
    print('PASS',checks,len(files),endpoints)
if __name__=='__main__':
    BASE_W=W/BASE.name
    summarize(sys.argv[1])
