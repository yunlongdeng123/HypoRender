"""Re-run the admitted four-frame chroma method on 17 observations. Review only."""
import sys,os,fcntl
import chroma
from runner import (D,J,read,write,code,sha,readiness,CASES,GPU,request,binding,assess,
                    require,rgb,paired,Path,consecutive)

def check_probe():
    root=D/'runs'
    old=read(root/'v1/probe/summary.json')
    require(old['stage']=='probe' and old['codes']==code() and old['coverage']==4,'four probes required')
    # Recalculate all four, including resuming exact pixels and the immutable digest.
    chroma.main('probe')
    receipt=root/'chroma1/probe/review.json'
    v=read(receipt)
    require(v['review_only'] and not v['policy_ticks'] and v['passes']==4 and
            all(not r['reject'] for r in v['rows']),'blocked colour candidate')
    return sha(receipt)

def run(gpu):
    prior=check_probe()
    st=readiness('short')
    require(st['approved']==17 and not st['rejected'],'missing short inputs '+str(st['rejected']))
    bars=[binding('short',i) for i in CASES['short']]
    require(consecutive(bars)==list(range(67,84)),'time')
    root=D/'runs/v1/short'
    records=[];seconds=0.;paired_delta=[]
    for arm in ('clean_clean','qwen_clean'):
        req=request(bars,'short',arm,root/'end083'/arm)
        rec=gpu.forward(req)
        seconds+=rec['seconds']
        checks,_=assess(req,rec,bars,None)
        for row in checks:
            row.update(arm=arm,receipt=sha(Path(req['out'])/'receipt.json'))
            records.append(row)
        print(arm,[(r['raw'],r['reject']) for r in checks if r['reject']],flush=True)
    for b in bars:
        i=b['raw']
        imgs=[rgb(root/'end083'/a/f'raw{i:03}.png') for a in ('clean_clean','qwen_clean')]
        paired_delta.append(dict(raw=i,metrics=paired(rgb(b['clean']),rgb(b['source']),*imgs,b['mask'])))
    write(root/'summary.json',dict(stage='short',prior=prior,codes=code(),clip=sha(Path(__file__)),records=records,
        seconds=seconds,coverage=17,paired=paired_delta,ready=False,review_only=True,offline_replay_ticks=[],
        selected='qwen_clean',rejected=[r['raw'] for r in records if r['reject'] and r['arm']=='qwen_clean']))
    chroma.main('short')
    out=read(D/'runs/chroma1/short/review.json')
    print('review only',out['passes'],'of 17')
    return out['passes']==17

if __name__=='__main__':
    if sys.argv[1:]!=['--gpu']:
        print('probe receipt',check_probe())
        sys.exit(0)
    with (J/'fullq/.gpu_slot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=GPU()
        try:
            if not run(gpu): raise SystemExit(3)
        finally:gpu.close()
