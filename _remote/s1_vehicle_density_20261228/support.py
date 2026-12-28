"""Audit supervised vehicle label areas and camera draw counts. No training."""
from pathlib import Path
import numpy as np,cv2,json,hashlib
from collections import Counter
from launch import R,sha,save,read,Z,base,B
cfg=read(R/'config_C.json')
keys=cfg['dynamic_actor_ids']
views=read(cfg['front3_views'])
assert sha(cfg['front3_views'])==cfg['front3_views_sha256']
# The 960 RGB path uses the same object labels. Count all stages on the 480 grid.
folders=[Z/'formal_R',Z/'formal_SH']+[base.W/'s1_h35_20261227/scale_z'/str(i)/'run' for i in range(10000,25001,5000)]
files=[q/'steps.jsonl' for q in folders]
seq=sum((base.rows(q) for q in files),[])
assert len(seq)==25000 and [v['step'] for v in seq]==list(range(1,25001))
counts={}; checks=hashlib.sha256()
for row in views:
    i,c=row['raw'],row['camera']
    if i%5==4:continue
    if c=='CAM_FRONT':
        p=R/'cache'/f'camera_{i:03}.npz'
        with np.load(p) as f:lab=f['labels'].reshape(320,480)
        checks.update(sha(p).encode())
    else:
        for k in ('valid','instance','semantic'):
            h=sha(row[k]);assert h==row['input_sha256'][k]
            checks.update(h.encode())
        sem=np.load(row['semantic'])
        ins=cv2.imread(row['instance'],-1)
        support=(cv2.imread(row['valid'],0)>0)&(sem>=13)&(sem<=18)
        lab=np.where(support,ins,0)
    counts[i,c]=np.array([np.count_nonzero(lab==t) for t in keys])
assert len(counts)==480
draw=np.array([counts[v['raw'],v['camera_name']] for v in seq])
def record(x):
    return {f'a{t-1}':dict(pixels=int(v.sum()),observed=int((v>0).sum()),large=int((v>=128).sum()),share=round(float(v.sum()/x.sum()),7)) for v,t in zip(x.T,keys)}
out={c:record(np.asarray([a for (_,name),a in counts.items() if c=='all' or c==name])) for c in ['all',*base.CAMS]}
windows={'pre600':(0,600),'growth':(0,1200),'after_cap':(1200,5000),'before_highres':(5000,10000),'highres':(10000,25000)}
stage={label:record(draw[x:y]) for label,(x,y) in windows.items()}
save(B/'support.json',dict(digest=checks.hexdigest(),source=sha(__file__),views=cfg['front3_views_sha256'],logs=[sha(q) for q in files],training=out,draws=stage,
    description='Counts of training identity-label pixels on the 480 grid, not photometric gradient mass. Front uses historical camera labels. Sides use valid box intersection with vehicle semantics. Window (start, end].',windows=windows))
for name in ['a7','a9','a17','a3']:
 print(name,out['all'][name],stage['growth'][name])
