"""Offline diagnostics of UniAD's emitted occupancy. Fixed a17 trajectory is used only here."""
from pathlib import Path
import sys,json,os
import numpy as np
O=Path(__file__).resolve().parent
J=O.parent
sys.path.insert(0,str(J))
from world import Scene,EGO,rot,read,h,write

def compact(x):
    return np.round(np.asarray(x,np.float64),5).tolist()

def analyze(sc,name):
    cfg=read(O/(name+'_capture.json'))
    root=J/'work'/name/'L1'
    assert h((root/'rollout.json').read_bytes())==cfg['source']
    seq=read(root/'rollout.json')['states']
    assert cfg['optimize'] and cfg['occ_head'] and not cfg['training']
    # Grid cell centers correspond to the declared xbound/ybound [-50,50] with 0.5 m bins.
    g=np.arange(200)*.5-49.75
    xy=np.stack(np.meshgrid(g,g),axis=-1)
    clip=(abs(xy[:,:,0])<=8)&(xy[:,:,1]>=-3)&(xy[:,:,1]<=20)
    display={};summary=[]
    for rec in cfg['steps']:
        i=rec['raw']
        r=seq[i]
        assert i==r['raw'] and rec['plan']==r['plan'] and rec['bgr']==r['uniad']['bgr_sha256']
        T=sc.rear(i,r['actors']['ego'])
        origin=T[:2,3]
        axis=T[:2,:2]@np.array([[0.,1.],[-1.,0.]])
        def box(pose,dim):
            center=(np.asarray(pose[:2])-origin)@axis
            R=rot(pose[2]).T@axis
            signs=np.array([[1,1],[1,-1],[-1,-1],[-1,1]])
            half=np.asarray(dim[:2])*.5
            corners=center+(signs*half)@R
            inside=(abs((xy-center)@np.linalg.inv(R))<=half).all(-1)
            return compact(corners),inside
        assert rec['entered'] and rec['occ_queries']>0
        with np.load(O/(name+f'_{i:03}.npz')) as z:
            masks=z['mask'].astype(bool);scores=z['scores']
        assert masks.shape==(5,200,200)
        assert np.array_equal(scores>cfg['threshold'],masks)
        assert masks.sum((1,2)).tolist()==rec['mask_counts']
        frames=[]
        for t,(mask,score) in enumerate(zip(masks,scores)):
            j=i+t*5
            poly,inside=box(sc.cut[j],sc.dims[j]['a17'])
            if t==0:assert np.allclose(sc.cut[j],r['actors']['a17'],atol=1e-6,rtol=0)
            frames.append(dict(dt=.5*t,cells=compact(xy[mask&clip]) if t<=1 else None,a17=poly,
                               hit=int((mask&inside).sum()),total=int(inside.sum()),peak=round(float(score[inside].max()),6)))
        pre=np.array(rec['before'],np.float32);post=np.array(rec['plan'],np.float32)
        delta=np.linalg.norm(post-pre,axis=1)
        kept=[];as_float=[]
        for t,p in enumerate(pre):
            # The pinned planning head assigns metric centers back to a torch.nonzero long tensor.
            pts=xy[masks[min(t+1,4)]].astype(np.float32)
            def count(v):return int(np.sum(np.sum((p-v)**2,axis=1)<cfg['radius']**2))
            kept.append(count(np.trunc(pts)))
            as_float.append(count(pts))
        assert (sum(kept)==0)==rec['unchanged']
        assert not rec['unchanged'] or np.all(delta==0)
        item=dict(raw=i,ego=box(r['actors']['ego'],EGO)[0],before=compact(pre),after=compact(post),
                  solved=not rec['unchanged'],kept=kept,shift_m=compact(delta),queries=rec['occ_queries'],frames=frames[:2])
        display[str(i)]=item
        summary.append(dict(raw=i,kept=kept,if_float=as_float,solved=item['solved'],shift_m=compact(delta),
                       hit=[x['hit'] for x in frames],total=[x['total'] for x in frames],peak=[x['peak'] for x in frames]))
        if i>=50:print(name,i,'hits',summary[-1]['hit'],'total',summary[-1]['total'],'peak',np.round(summary[-1]['peak'],3),
                       'kept',kept,'if_float',as_float,'shift',compact(delta))
    return display,dict(capture=h((O/(name+'_capture.json')).read_bytes()),stats=summary)

def main():
    sc=Scene();overlay={};summary={}
    for name in os.environ.get('CASES','diff115,native115').split(','):
        overlay[name],summary[name]=analyze(sc,name)
    write(O/'overlay.json',overlay)
    write(O/'coverage.json',summary)
if __name__=='__main__':main()
