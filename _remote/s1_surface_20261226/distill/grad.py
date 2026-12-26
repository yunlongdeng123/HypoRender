"""Deterministic CPU replay of an actual diffusion candidate, up to dL/dRGB.
No surrogate SH, model updates or production targets. Separate processes audit the restart.
"""
import os,time,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from refresh import *
import torch
torch.set_num_threads(1)

def signed(payload):
    return dict(payload=payload,sha256=fingerprint(encode(payload)))

def bind(folder):
    report=read(folder/'refresh.json')
    key=report['key'];cache=key['cache']
    assert fingerprint(encode(key))==report['stamp'] and cache['dry_run'] and not key['accepted_for_training']
    assert key['projection_sha']==sha(HERE/'projection.py') and key['code']==sha(HERE/'refresh.py')
    old=key['source']=='archive'
    query=(ARCHIVE/'road' if old else folder)/'query'
    teacher=(ARCHIVE/'vc01' if old else folder)/'output/receipt.json'
    assert key['query']==sha(query/'manifest.json') and key['teacher_receipt']==sha(teacher)
    m=read(query/'manifest.json')
    assert cache['student_sha256']==m['checkpoint_sha256']==(OLD_SHA if old else A_SHA)
    plan=oc.restore(folder/'cache',cache,5000,dry_run=True)
    assert len(plan['samples'])==len(m['frames'])==16 and m['raw']==77
    sig=dict(stamp=report['stamp'],manifest=cache['manifest_sha256'],source=sha(__file__),
            query=key['query'],torch=str(torch.__version__),camera='CAM_FRONT',raw=77)
    return sig,cache,m,query,plan['samples'],report,old

def replay(folder,mode):
    started=time.monotonic()
    sig,cache,m,query,rows,report,old=bind(folder)
    cp=folder/'cursor.json';full=folder/'full.json'
    if mode=='resume':
        stored=read(cp);state=stored['payload']
        assert stored==signed(state) and state['binding']==sig and state['next']==8 and len(state['rows'])==8
        out=state['rows']
    else:
        assert mode=='full'
        out=[]
    for i in range(len(out),16):
        row=rows[i];frame=m['frames'][i]
        f=frame['views']['front'] if old else frame
        assert row['index']==frame['index']==i and row['raw']==77 and row['camera']=='CAM_FRONT'
        path=query/f['file']
        assert sha(path)==f['sha256']
        with np.load(path,allow_pickle=False) as a:rgb=a['rgb']
        pred=torch.from_numpy(rgb).permute(2,0,1).float().div(255).requires_grad_()
        target,masks=oc.load_sample(folder/'cache',cache,5000,i,dry_run=True,device='cpu')
        ok=oc._eligible({k:a.bool() for k,a in masks.items()})
        assert int(ok.sum())==row['count']>0 and torch.equal(pred[:,~ok],target[:,~ok])
        delta=pred-target.detach()
        loss=delta.abs()[:,ok].mean()
        g=torch.autograd.grad(loss,pred)[0]
        expected=delta.detach().sign()/(3*row['count'])
        assert torch.isfinite(g).all() and torch.isfinite(loss) and torch.allclose(g,expected,rtol=1e-6,atol=0)
        assert not g[:,~ok].any() and not g[:,masks['vehicle'].bool()].any()
        assert not g[:,:50].any() and pred.grad is None
        out.append(dict(index=i,count=row['count'],loss=float(loss),pixels_with_gradient=int(g.any(0).sum()),
              gradient_sha256=fingerprint(g.contiguous().numpy().tobytes())))
        if i==7:save(cp,signed(dict(binding=sig,next=8,rows=out)))
    result=signed(dict(binding=sig,rows=out))
    elapsed=time.monotonic()-started
    if mode=='full':
        save(full,dict(result=result,elapsed_s=elapsed))
        print('full pass',result['sha256'],elapsed,flush=True)
        return
    previous=read(full)
    assert previous['result']==result and not (folder/'cache/training/latest.json').exists()
    bad={**cache,'student_sha256':OLD_SHA if cache['student_sha256']==A_SHA else A_SHA}
    blocked=report['blocked'].copy()
    blocked['other_student']=checked_call('stale',lambda:oc.restore(folder/'cache',bad,5000,dry_run=True))
    blocked['bad_hash']=checked_call('stale',lambda:oc.restore(folder/'cache',dict(cache,manifest_sha256='0'*64),5000,dry_run=True))
    assert sum(r['count'] for r in out)==report['diagnostic']['sample_counts']['accept']
    record=dict(source='archived real ViewCrafter / visibility 5K' if old else 'real ViewCrafter / A 5K',
        cache=cache,binding=sig,elapsed_s=dict(refresh=report['elapsed_seconds'],full=previous['elapsed_s'],resumed=elapsed),
        restart_at=8,identical_suffix=8,full_and_resumed_sha256=result['sha256'],blocked=blocked,
        active_pixels=sum(r['pixels_with_gradient'] for r in out),accepted_pixels=sum(r['count'] for r in out),
        image_gradient_only=True,outside_and_vehicles_nonzero=0,optimizer_steps=0,production=False,rows=out)
    save(folder/'replay.json',record)
    if old:save(HERE/'records/replay.json',record)
    print('cold restart',result['sha256'],record['elapsed_s'],record['active_pixels'],blocked,flush=True)

if __name__=='__main__':
    assert __debug__
    replay(trial(sys.argv[1]),sys.argv[2])
