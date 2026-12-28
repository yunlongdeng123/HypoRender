"""Strict training-only front-camera negative-supervision preflight. No labels persisted."""
from pathlib import Path
import sys,os,json
B9=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(B9/'diagnosis/masks'))
from audit import *
from collections import Counter
cv2.setNumThreads(1)
torch.set_num_threads(1)
def execute():
    cache=loadcache()
    history=Counter()
    log=J/'scale_z/25000/run/steps.jsonl'
    for r in map(json.loads,log.open()):
        if r['camera_name']==CAM['F']:history[r['raw']]+=1
    assert set(history)==set(i for i in range(199) if i%5!=4)
    assert sha(LR/'training_confidence.pt')==sha(log.parent/'training_confidence.pt')
    cal=read(MV/'data/calibration.json')['CAM_FRONT']
    k=np.asarray(cal['K']);dist=np.asarray(cal['source_distortion'])
    grid=np.indices((320,480),dtype='f')[::-1].transpose(1,2,0).copy()
    remap=cv2.undistortPoints((grid+.375).reshape(-1,1,2),k,dist,P=k).reshape(320,480,2)
    valid=(remap[:,:,0]>=0)&(remap[:,:,0]<479)&(remap[:,:,1]>=0)&(remap[:,:,1]<319)
    outdir=Path(__file__).parent
    groups=defaultdict(Counter);records=[];dig=hashlib.sha256()
    for i in sorted(history):
        pts=readframe(i);v=loadview(i,'F',cache,pts)
        m=rows[i,'F']
        for key in ['instance','valid','semantic']:
            assert sha(Path(m[key]))==m['input_sha256'][key]
        label=cv2.imread(m['instance'],-1)
        mask=cv2.imread(m['valid'],0)>0
        sem=np.load(m['semantic'])
        rect=np.where(mask&np.isin(sem,[13,14,15,16,17,18])&np.isin(label,actors),label,0).astype(np.uint8)
        kernel=np.ones((7,7),'B')
        lo=cv2.erode(rect,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        hi=cv2.dilate(rect,kernel)
        body=cv2.remap(np.where(lo==hi,lo,0).astype('B'),remap,None,cv2.INTER_NEAREST)
        body[~valid]=0
        own=v['ids'];pp=v['xy']
        assert len(np.unique(pp))==len(pp)
        tag=np.isin(own,actors)
        ref=np.zeros(len(pp),bool);ref[tag]=reference_front(i,pts,v['source_idx'][tag])
        both=tag&ref&(body.flat[pp]==own)
        gt=v['dep'].flat[pp]/scale
        checked=both&(gt>0)&(abs(gt-v['z'])<=.30)
        legacy=v['labels'];no_conflict=(legacy.flat[pp]==0)|(legacy.flat[pp]==own)
        neg=~v['md'].flat[pp]
        selected=checked&no_conflict&neg
        static=(cv2.erode((legacy==0).astype('B'),np.ones((5,5),'B'),borderType=cv2.BORDER_CONSTANT,borderValue=1)>0)
        assert not np.any(v['md'].flat[pp[selected]])
        avoid=np.zeros_like(v['md']);avoid.flat[pp[selected]]=True
        dig.update(i.to_bytes(2,'little')+np.packbits(avoid).tobytes())
        # Gradient probe at P=0.5. Replace only the conflicting negative target term.
        target=torch.from_numpy(v['md'].astype('f'))[None]
        pred=torch.full_like(target,.5,requires_grad=True)
        original=hybrid.full_dynamic_opacity_mse(pred,target)
        gate=torch.from_numpy(avoid)[None]
        diagnostic=((pred-target).square()*(~gate)).mean()
        g0,=torch.autograd.grad(original,pred)
        g1,=torch.autograd.grad(diagnostic,pred)
        assert torch.equal(g0[~gate],g1[~gate]) and (g1[gate]==0).all() and (g0[gate]>0).all()
        for tagid in np.unique(own[tag]):
            only=own==tagid
            r=dict(raw=i,actor=names[int(tagid)],rays=int(only.sum()),consensus=int((both&only).sum()),
              supported=int((checked&no_conflict&only).sum()),negative=int((selected&only).sum()),
              also_background_anchor=int((selected&only&static.flat[pp]).sum()))
            records.append(r)
            for name in ('all',r['actor']):
                groups[name].update({k:n for k,n in r.items() if k not in ('raw','actor')})
                groups[name].update(dict(frames=1,changed_frames=int(r['negative']>0)))
    result=dict(source=sha(Path(__file__)),audit=sha(B9/'diagnosis/masks/audit.py'),reader=sha(B9/'diagnosis/masks/pathways.py'),
         sampler=sha(log),views=160,train=list(sorted(history)),mask_sha256=dig.hexdigest(),groups=dict(groups),
         records=records,check='At alpha=.5, the unchanged 480x320 dynamic alpha MSE has positive dL/dP on each selected cell. Its diagnostic using the original mean denominator masks negative terms only. Zero gradient on the selected entries and identical on all others. No rendering or training. Static anchors are counted separately.',
         selection='Nearest tracked lidar in historical front raster, independent exposure-corrected same-object 5x5 semantic support AND Brown remap to 7x7 same-object semantic core, valid, cache depth within .30 m, no other labelled instance, old dynamic target false. Each pixel counted once.')
    print({k:groups[k] for k in ['all','a3','a17']})
    path=outdir/'train_front.json'
    raw=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if path.exists():assert path.read_bytes()==raw
    else:path.write_bytes(raw)
if __name__=='__main__':execute()
