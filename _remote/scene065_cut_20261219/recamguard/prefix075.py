"""Causal fixed-state assay. Retain ReCam history length and isolate the number of source changes."""
from runner import D,J,L,read,sha,require,state,inspect_input,binding,consecutive,code,CASES,write,GPU,result,frame,rgb,paired
from recamguard.audit import service_run
from guard import SERVICE
from pathlib import Path
import sys
import numpy as np

BASE=D/'runs/prefix075'
ARMS={'baseline':76,'last':75,'nine':67}

def prepare():
    root=L/'raw075'
    history=list(range(59,76))
    original=service_run(L,read(root/'diffusion.json'),history,root/'recam.png',SERVICE)
    items=[];prev=None
    for i in history:
        if i<67:
            b=state(i,load_maps=False)
            b.update(condition=b['clean'],source=b['clean'])
        else:
            b=binding('short',i)
            check,prev=inspect_input(b,prev)
            require(not check['reject'],'unaccepted frame '+str(i))
        items.append(b)
    require(consecutive(items)==history,'input order')
    return original,items

def build(arm,items):
    rows=[]
    for b in items:
        i=b['raw']
        s=b['source'] if i>=ARMS[arm] else b['clean']
        c=b['clean']
        rows.append(dict(raw=i,source=str(s),condition=str(c),binding=b['card'],
                         source_sha256=sha(s),condition_sha256=sha(c)))
    require([r['raw'] for r in rows if r['source_sha256']!=r['condition_sha256']]==list(range(ARMS[arm],76)),
            'unexpected difference')
    return dict(stage='prefix075',arm=arm,inputs=rows,out=str(BASE/arm),review_clip=False,
                code=dict(code(),assay=sha(Path(__file__))))

def compute(gpu=None):
    old,items=prepare()
    b=items[-1]
    clean,native,q,m=rgb(b['clean']),rgb(b['native']),rgb(b['source']),b['mask']
    rec={};images={}
    for arm in ARMS:
        req=build(arm,items)
        doc=gpu.forward(req) if gpu else result(req)
        row,=doc['outputs']
        require(row['raw']==row['latest_input']==75 and not row['uses_future'] and row['position']==68,'future')
        im=images[arm]=rgb(BASE/arm/'raw075.png')
        check=frame(native,clean,clean if arm=='baseline' else q,im,m)
        rec[arm]=dict(receipt=sha(BASE/arm/'receipt.json'),sha256=row['sha256'],seconds=doc['seconds'],
                      qwen_frames=list(range(ARMS[arm],76)),audit=check)
        print('raw075',arm,check['reject'],flush=True)
    doc=dict(code=sha(Path(__file__)),original=old,states=[59,75],readout=68,steps=12,grid=121,
        original_exact_rgb=bool(np.array_equal(images['baseline'],rgb(L/'raw075/recam.png'))),
        records=rec,paired={k:paired(clean,q,images['baseline'],images[k],m) for k in ('last','nine')},
        review_only=True,applied_actions=0)
    write(BASE/'comparison.json',doc)
    return rec

def approved():
    records=compute()
    require(not records['baseline']['audit']['reject'],'control blocked')
    return {arm:dict(arm=arm,sha256=r['sha256'],path=str(BASE/arm/'raw075.png'),receipt=r['receipt'])
            for arm,r in records.items() if not r['audit']['reject']}

if __name__=='__main__':
    require(__debug__,'optimized mode')
    if sys.argv[1:]==['--gpu']:
        gpu=GPU()
        try: compute(gpu)
        finally:gpu.close()
    else:
        print('verified probe history',prepare()[0])
