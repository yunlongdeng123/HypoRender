"""A single admission-only refresh of a ViewCrafter generation.
A preview can never authorize optimizer updates. A new checkpoint requires a new refresh directory.
"""
from projection import *
import sys,fcntl,contextlib
def trial(tag):
    if not tag.isalnum() or len(tag)>32:raise ValueError('simple trial name required')
    return DATA/tag
def baseline():
    d=ARCHIVE/'road';q=d/'query';run=ARCHIVE/'vc01'
    views,m,rc=archive()
    a=read(run/'spec.json')
    assert sha(run/'spec.json')=='9cb85b64f234236829de573dd68e94f7fab70d5129a46c5cce60795da4feb552'
    return views,m,rc,q,run/'output',Path(read(d/'job/complete.json')['checkpoint']),{n:a[n] for n in ['teacher_file','teacher_sha256','world_file','world_sha256']}
def current(folder):
    q=folder/'query';teacher=folder/'output'
    m=read(q/'manifest.json')
    assert m['raw']==77 and m['edited']==[] and m['checkpoint_sha256']==A_SHA
    assert m['generator']==sha(HERE/'snapshot.py')
    rc=read(teacher/'receipt.json')
    assert len(m['frames'])==16 and m['adapter_sha256']==sha(ADAPTER)
    views=[]
    for i,f in enumerate(m['frames']):
        assert f['index']==i
        p=q/f['file']
        assert f['sha256']==sha(p) and f['teacher_sha256']==sha(q/'teacher'/f'{i:03}.png')
        assert all(all(r%5!=4 for r in v['trajectory_raws']) for v in f['views'].values())
        with np.load(p,allow_pickle=False) as a:
            v=dict(a)
        for field in ('K','T_source_world_from_camera'):
            np.testing.assert_array_equal(np.asarray(f['views']['front'][field]),v[field])
        v=enrich(v,valuecheck(rc,i,q/'teacher',teacher))
        views.append(v)
    from binding import sources
    refs=sources(folder/'runtime',folder,rc,m)
    return views,m,rc,q,teacher,Path(m['checkpoint']),refs
def make_spec(folder,views,m,rc,q,teacher,weight,refs):
    assert weight.is_file() and sha(weight)==m['checkpoint_sha256']
    meta=read(Path(str(weight)+'.json'))
    assert meta['sha256']==m['checkpoint_sha256'] and meta['method']=='SH'
    assert meta['step']==m['step']==5000 and meta['status']=='COMPLETE_STATE_SAVED'
    assert m['raw']==77 and m['edited']==[] and m['teacher_camera']=='CAM_FRONT'
    assert m['source']=='frozen_student_render_only'
    assert len(views)==len(m['frames'])==16
    raws=sorted(set([77]+[r for f in m['frames'] for z in f['views'].values() for r in z['trajectory_raws']]))
    assert all(0<=i<=198 and i%5!=4 for i in raws)
    part=folder/'targets';part.mkdir(exist_ok=True)
    s=dict(step=m['step'],seed=rc['seed'],origin='real',edited=[],samples=[],student_sha256=meta['sha256'],student_file=str(weight),**refs)
    for i,(v,f) in enumerate(zip(views,m['frames'])):
        target=part/f'{i:03}.png';mask=target.with_suffix('.npz');pose=target.with_suffix('.json')
        rgb=v['output'];vehicle=v['vehicle'];static=v['static'];accepted=v['accept']
        p=dict(raw=77,index=i,camera='CAM_FRONT',right_m=f['right_m'],views=f['views'])
        valid=v['valid'];seen=v['seen']
        flags=dict(visible=seen,accepted=accepted,static=static,reliable=valid,vehicle=vehicle,edit=np.zeros_like(valid))
        assert np.array_equal(oc._eligible(flags),accepted) and (rgb[~accepted]==v['rgb'][~accepted]).all()
        if not target.exists():Image.fromarray(rgb).save(target)
        if not mask.exists():np.savez_compressed(mask,**flags)
        if not pose.exists():save(pose,p)
        assert read(pose)==p and np.array_equal(np.array(Image.open(target)),rgb)
        with np.load(mask,allow_pickle=False) as qflags:
            assert set(qflags.files)==set(flags) and all(np.array_equal(qflags[k],flags[k]) for k in flags)
        ref=q/'teacher'/target.name
        s['samples'].append(dict(raw=77,index=i,input_raws=raws,camera='CAM_FRONT',reference_file=str(ref),reference_sha256=sha(ref),
            pose_file=str(pose),pose_sha256=sha(pose),target=str(target),masks=str(mask)))
    return s
def checked_call(reason,func):
    try:func()
    except oc.Invalid as e:
        assert reason in str(e),str(e)
        return str(e)
    raise AssertionError('expected rejection '+reason)
def prepare(folder,dataset,source):
    tic=time.monotonic()
    views,m,rc,q,teacher,weight,refs=dataset()
    summary=assess(views)
    spec=make_spec(folder,views,m,rc,q,teacher,weight,refs)
    receipt=oc.publish(folder/'cache',spec,dry_run=True)
    assert receipt==oc.publish(folder/'cache',spec,dry_run=True)
    restored=oc.restore(folder/'cache',receipt,5000,dry_run=True)
    assert len(restored['samples'])==16
    assert sum(r['count'] for r in restored['samples'])==summary['sample_counts']['accept']
    blocked={}
    blocked['early']=checked_call('off schedule',lambda:oc.publish(folder/'cache',spec))
    blocked['expired']=checked_call('refresh required',lambda:oc.restore(folder/'cache',receipt,8000,dry_run=True))
    blocked['production']=checked_call('dry run cannot update',lambda:oc.consume(folder/'cache',receipt,5000,0,None,None,
                       raw=77,camera='CAM_FRONT',index=0,pose_sha256=''))
    fresh={**spec,'samples':[dict(s,input_raws=[77,78,79]) for s in spec['samples']]}
    blocked['held']=checked_call('holdout',lambda:oc.publish(folder/'cache',fresh,dry_run=True))
    assert not any((folder/'cache/training').glob('latest.json'))
    key=dict(source=source,student=sha(weight),raw=m['raw'],step=m['step'],code=sha(__file__),projection_sha=sha(HERE/'projection.py'),
             teacher_receipt=sha(teacher/'receipt.json'),query=sha(q/'manifest.json'),cache=receipt,
             production_review=False,optimizer_steps=0,accepted_for_training=False)
    stamp=fingerprint(encode(key))
    if (folder/'refresh.json').exists():assert read(folder/'refresh.json')['stamp']==stamp
    report=dict(key=key,stamp=stamp,diagnostic=summary,blocked=blocked,input_raws=spec['samples'][0]['input_raws'],
          reason='Single camera, one time, preview only. No production approval.',
          elapsed_seconds=time.monotonic()-tic)
    save(folder/'refresh.json',report)
    print('preview',source,stamp,summary['sample_counts'],summary['diagnostic'],blocked,flush=True)
def main():
    tag=sys.argv[1]
    folder=trial(tag);folder.mkdir(exist_ok=True,parents=True)
    source='archive' if tag=='archive' else 'A'
    with (folder/'refresh.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(folder,baseline if source=='archive' else lambda:current(folder),source)
if __name__=='__main__':main()
