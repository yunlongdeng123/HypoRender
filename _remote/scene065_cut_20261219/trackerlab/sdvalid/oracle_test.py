"""Light CPU tests for the no-feedback post-hoc audit, without model inference."""
import sys
from types import SimpleNamespace
import torch
import numpy as np
from oracle import D,J,Capture,decoder,project,study,sources

def row(dec, sc, M, history, i, cut, confidence):
    n=12
    ego=history[i]['actors']['ego']
    native=np.array(history[i]['sparsedrive']['plan_native'])
    plan=torch.as_tensor(native,dtype=torch.float32).repeat(1,3,6,1,1)
    cls=torch.zeros(1,3,6)
    cls[0,:,0]=1
    cls[0,:,5]=.75
    # Mode 5 brakes, five equal competing modes retain the original path.
    plan[:,:,5]*=.05
    a=torch.zeros(1,n,11);a[:,:,0]=150.;a[:,:,7]=1.
    scores=torch.full((1,n,10),-8.)
    grp=torch.arange(n)[None,:]
    mock=dict(det_anchors=a,det_confidence=scores[:,:,0].sigmoid(),labels=torch.zeros(1,n))
    box,deltas,_=project(sc,i,ego,cut,M,mock)
    mov=torch.zeros(1,n,6,12,2)
    if confidence is not None:
        scores[0,9,0]=torch.logit(torch.tensor(confidence))
        a[0,9,:8]=torch.tensor(box)
        mov[0,9,:,:6]=torch.tensor(deltas)
    det={'prediction':[a],'classification':[scores],'instance_id':grp}
    motion={'classification':[torch.zeros(1,n,6)],'prediction':[mov]}
    data={'gt_ego_fut_cmd':torch.tensor([[0,0,1]])}
    expected=dec.select(det,motion,cls,plan,data)
    model=SimpleNamespace(head=SimpleNamespace(motion_plan_head=SimpleNamespace(planning_decoder=dec)))
    tap=Capture(model)
    assert 'select' not in vars(dec)
    with tap:
        observed=dec.select(det,motion,cls,plan,data)
    assert 'select' not in vars(dec) and 'rescore' not in vars(dec)
    assert all(torch.equal(p,q) for p,q in zip(expected,observed))
    rec=tap.record
    frozen={k:v.clone() for k,v in rec.items() if torch.is_tensor(v)}
    r=study(dec,rec,sc,i,ego,cut,M)
    assert all(torch.equal(v,rec[k]) for k,v in frozen.items())
    assert r['command']==2 and r['physical_s'][5] is None
    assert r['association']['anchor']==(None if confidence is None else 9)
    return r


def main():
    sys.path[:0]=[str(J),str(J/'trackerlab/bev065')]
    import world as w
    sc=w.Scene()
    dec=decoder()
    for cut,label in ((False,'base'),(True,'L1')):
        ref=J/'work/sd_live_native'/label
        history=w.read(ref/'rollout.json')['states']
        M=np.array(w.read(ref/'driver.json')['lidar_to_common'])
        for conf in (None,.25,.75):
            r=row(dec,sc,M,history,25,cut,conf)
            print(label,conf,r['physical_s'],r['arms'])
            assert 2.6<r['physical_s'][0]<2.8
            if cut:
                assert r['arms']['joint']['mode']==5
                assert r['native']==(5 if conf==.75 else 0)
                if conf is not None:
                    assert r['arms']['confidence']['mode']==5 and r['arms']['remove']['mode']==0
    print('PASS',sources())

if __name__=='__main__':
    main()

