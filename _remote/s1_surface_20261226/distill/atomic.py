"""Crash after atomic generation commit and before publishing latest.json.
Use the exact 16 real archive targets. No training or invented checkpoint bytes.
"""
from refresh import *
import subprocess

def context():
    folder=trial('archive')
    report=read(folder/'refresh.json')
    root=folder/'cutover'
    source=ARCHIVE/'vc01';query=ARCHIVE/'road/query'
    rc=report['key']['cache']
    assert rc['dry_run'] and rc['student_sha256']==OLD_SHA and rc['step']==5000
    orig=read(source/'spec.json')
    assert sha(source/'spec.json')=='9cb85b64f234236829de573dd68e94f7fab70d5129a46c5cce60795da4feb552'
    keys=['teacher_file','teacher_sha256','world_file','world_sha256']
    weight=Path(read(ARCHIVE/'road/job/complete.json')['checkpoint'])
    spec=dict(origin='real',step=5000,seed=123,edited=[],student_sha256=OLD_SHA,student_file=str(weight),
              samples=[],**{k:orig[k] for k in keys})
    for i in range(16):
        im=folder/'targets'/f'{i:03}.png';pose=im.with_suffix('.json');ref=query/'teacher'/im.name
        spec['samples'].append(dict(raw=77,index=i,input_raws=[77,78],camera='CAM_FRONT',reference_file=str(ref),
            reference_sha256=sha(ref),pose_file=str(pose),pose_sha256=sha(pose),target=str(im),masks=str(im.with_suffix('.npz'))))
    return root,rc,spec

def interrupt():
    root,rc,spec=context()
    original=os.replace
    def crash(src,dst):
        if Path(dst).name=='latest.json':
            assert (Path(dst).parent/rc['manifest_sha256']/'manifest.json').is_file()
            os._exit(75)
        return original(src,dst)
    os.replace=crash
    oc.publish(root,spec,dry_run=True)
    raise RuntimeError('publication fault was not injected')

def run():
    start=time.monotonic()
    root,rc,spec=context()
    if (root/'result.json').exists():
        saved=read(root/'result.json')
        assert saved['source']==sha(__file__) and saved['manifest']==rc['manifest_sha256']
        assert len(oc.restore(root,rc,5000,dry_run=True)['samples'])==16
        print('previous crash verified',saved)
        return
    assert not root.exists()
    code=subprocess.run([sys.executable,'-B',__file__,'--interrupt']).returncode
    assert code==75 and not list(root.glob('*/latest.json'))
    files=list(root.glob('*/'+rc['manifest_sha256']+'/manifest.json'))
    assert len(files)==1 and sha(files[0])==rc['manifest_sha256']
    identity=files[0].stat().st_ino
    blocked={}
    blocked['unpublished']=checked_call('stale or missing',lambda:oc.restore(root,rc,5000,dry_run=True))
    assert rc==oc.publish(root,spec,dry_run=True)
    assert files[0].stat().st_ino==identity
    assert len(oc.restore(root,rc,5000,dry_run=True)['samples'])==16
    ticks=[34999,35000,35001,37999,38000,38001]
    due=[t for t in ticks if oc.due(t)]
    assert due==[35000,38000]
    # A later scheduling signal must not turn old teacher material into a new generation.
    blocked['mono_at_boundary']=checked_call('single-view',lambda:oc.publish(root,dict(spec,step=35000)))
    blocked['reuse_student']=checked_call('student unchanged',lambda:oc.publish(root,dict(spec,step=35000),dry_run=True))
    assert len(oc.restore(root,rc,5000,dry_run=True)['samples'])==16
    record=dict(source=sha(__file__),manifest=rc['manifest_sha256'],crash_code=code,
        published_before_retry=False,immutable_generation_preserved=True,restored=16,optimizer_steps=0,
        due_examples=due,checked_steps=ticks,blocked=blocked,elapsed_seconds=time.monotonic()-start)
    save(root/'result.json',record)
    save(HERE/'records/cutover.json',record)
    print(record)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['--interrupt']:interrupt()
    elif not sys.argv[1:]:run()
    else:raise ValueError('archive only')
