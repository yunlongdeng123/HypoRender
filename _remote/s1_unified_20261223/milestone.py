"""Run exactly S1 5000. Separate GPU finalization from no-GPU scoring."""
import os,time,sys,fcntl
from pathlib import Path
import launch065 as l
from assemble import A,D,PY,save,read,sha

g=D/'gpu'
h=read(D/'ready.json')['hash']
root=D/'runs'/h/'r1'
out=root/'eval_complete_005000'
p=root/'formal_5000/complete_005000.pt'

def render():
    import replay065 as q
    import numpy as np
    from PIL import Image
    # Additional exact 480x320 output for comparing matched archived predictions.
    orig=q.canvas
    keys=[(r,c) for r in range(199) for c in q.CAMERAS]
    saved=[]
    k=iter(keys)
    def capture(t):
        i,c=next(k)
        im=orig(t)
        if i%5==4:
            path=g/'same5'/f'{i:03d}_{c}.png'
            a=t.detach().cpu().numpy().transpose(1,2,0)
            Image.fromarray(np.rint(a.clip(0,1)*255).astype('B')).save(path)
            saved.append(dict(raw=i,camera=c,path=str(path),sha256=sha(path)))
        return im
    (g/'same5').mkdir()
    q.canvas=capture
    q.main(p,out,False)
    data=read(out/'eval.json')
    assert [(e['raw'],e['camera']) for e in data['images']]==keys and len(saved)==117
    save(g/'same5/images.json',saved)

def validate():
    from PIL import Image
    l.checkpoint(p)
    ev=read(out/'eval.json')
    assert ev['source']==sha(p) and not ev['engineering'] and ev['step']==5000
    assert len(ev['images'])==597 and sum(x['holdout'] for x in ev['images'])==117
    assert len({(r['raw'],r['camera']) for r in ev['images']})==597
    for r in ev['images']:
        assert sha(r['path'])==r['sha256']
    raw=read(g/'same5/images.json')
    assert len(raw)==117
    table={(e['raw'],e['camera']):e for e in ev['images'] if e['holdout']}
    for r in raw:
        assert sha(r['path'])==r['sha256']
        match=table.pop((r['raw'],r['camera']))
        with Image.open(r['path']) as x,Image.open(match['path']) as y:
            b=x.resize((832,555),getattr(Image,'Resampling',Image).BILINEAR).crop((0,38,832,518))
            assert x.size==(480,320) and b.tobytes()==y.tobytes()
    assert not table
    return dict(path=str(p),sha256=sha(p),views=597,native_holdout=117,eval_sha256=sha(out/'eval.json'),
                hold_sha256=sha(g/'same5/images.json'),gpu=read(root/'bind.json'),formal_updates=5000,
                script=sha(Path(__file__)),gated_by=sha(root/'smoke_passed.json'))

def run_gpu():
    start=time.monotonic()
    while not (g/'smoke.exit').exists():
        if time.monotonic()-start>3600:raise TimeoutError()
        time.sleep(2)
    assert int((g/'smoke.exit').read_text())==0
    assert l.identity()['hash']==h and not (root/'passed_5000.json').exists()
    with l.LOCK.open('rb') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bind=dict(cpu=h,**l.hardware())
        gate=read(root/'smoke_passed.json')
        assert bind==read(root/'bind.json')==gate['binding'] and gate['cuda_seconds']>=600
        assert gate['full_restore']['tensors']>0 and len(gate['replay_loss_diff'])==11 and max(gate['replay_loss_diff'])<=.002
        print('SMOKE PASSED', gate,flush=True)
        a,t1,r=l.train(root,'formal_R','R','warmup',2000)
        print('FORMAL 2000',a,flush=True)
        ck,t2,s=l.train(root,'formal_5000','SH','formal',5000,a,True)
        assert ck==p and len(t1)==2000 and len(t2)==3000 and not s['counters']['smoke']
        assert s['origin']['sha256']==sha(a) and t2[-1]['shadow_active']
        print('FORMAL 5000',p,flush=True)
        if not (out/'eval.json').exists():
            l.call(root/(out.name+'.log'),[PY,'-Bu',A/'milestone.py','render'])
        save(g/'confirmed.json',validate())
        print('GPU SAVED',flush=True)

def score():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert l.identity()['hash']==h and read(g/'confirmed.json')==validate()
    report=l.review(root,p,False)
    save(root/'passed_5000.json',dict(path=str(p),sha256=sha(p),evaluation=report,steps=5000))
    print('SCORED',report)

if __name__=='__main__':
    assert __debug__
    {'gpu':run_gpu,'render':render,'cpu':score}[sys.argv[1]]()
