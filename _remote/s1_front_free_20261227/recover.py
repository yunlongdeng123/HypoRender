"""Resume only physical export after the failed rolling-checkpoint upload. No optimizer call."""
from launch import *
with LOCK.open('rb') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q=ready();dev=gpu();n='F10';root=G/n;job=root/'job';dst=job/'formal_SH'
    assert read(G/'identity.json')==dev==read(G/'engineering/passed.json')['identity']
    s=read(dst/'verified.json');p=Path(s['checkpoint'])
    assert s['parent_sha256']==PIN and verify(p,10000)['sha256']==s['sha256'] and s['updates']==5000
    assert s['log']==sha(dst/'steps.jsonl') and s['draws']==read(LEGACY/'records/run.json')['stages']['10k']['draws']
    assert mem()>540000000
    gate=sha(G/'engineering/passed.json')
    ev=export(n,p,root)
    save(job/'complete.json',dict(s,name=n,training_updates=10000,hardware=dev,evaluation=ev,smoke_sha=gate,finished=time.time()))
    assert gpu()==dev and q==ready()
    save(G/'completed.json',dict(gpu=dev,updates=5000,smoke=gate,checkpoints={n:sha(job/'complete.json')},time=time.time(),
       recovery=dict(phase='export',optimizer_updates=0,source=sha(__file__),original_log=sha(G/'controller.log'))))
    status('complete')
