"""Held-out time replication. No new laser inputs or fit. Match static class pixels without depth or epipolar gating."""
import epipolar as e
from fixed import *
from types import FunctionType
import numpy as np,inspect
from functools import lru_cache
test=tuple(range(4,199,5))
source=inspect.getsource(e.features)
assert source.count('train/physical')==1 and source.count('assert i in TRAIN')==1
module=vars(e).copy()
module['TEST']=test
exec(compile(source.replace('train/physical','holdout/physical').replace('assert i in TRAIN','assert i in TEST'),'<heldout>','exec'),module)
pair=FunctionType(e.pair.__code__,module)
def main():
    path=e.HERE/'clone/space.json';doc=read(path)
    off={int(k):v for k,v in doc['offset_m'].items()}
    assert doc['rank']==159 and set(off)==set(e.TRAIN) and not set(off)&set(test)
    z={i:(off[i-1]+off[i+1])*.5 for i in test}
    pairs=[(i,i+h) for i in test for h in [5,10,20,30] if i+h in test]
    rows=[];miss=[]
    for c in CAMS:
        for i,j in pairs:
            rec=pair(i,j,c,z[i]-z[j])
            if rec:rows.append(rec)
            else:miss.append((i,j,c))
        print(c,len(rows),flush=True)
    summary={}
    for label,cond in [('early',lambda r:r['i']<55 and r['baseline']>2),('moving',lambda r:r['baseline']>2),('late',lambda r:r['i']>=100),('all',lambda r:True)]:
        for c in [*CAMS,'all']:
            sel=[r for r in rows if (c=='all' or r['cam']==c) and cond(r)]
            if not sel:continue
            residual=np.array([[r[k][0] for k in ('old','adjust','reverse')] for r in sel])
            sign=residual[:,1]-residual[:,0];est=[r for r in sel if r['estimated'] is not None]
            summary[label+'_'+c]=dict(units=len(sel),matches=sum(r['n'] for r in sel),median_px=np.median(residual,0).round(5).tolist(),
                mean_px=residual.mean(0).round(5).tolist(),better=int((sign<0).sum()),worse=int((sign>0).sum()),
                under2=[round(sum(r['under2'][k] for r in sel)/sum(r['n'] for r in sel),5) for k in range(2)],
                image_only_valid=len(est),height_median_abs_error=np.median([[abs(r['estimated'][0]),abs(r['estimated'][0]-r['dz'])] for r in est],0).round(5).tolist() if est else None)
            if c=='all':print(label,summary[label+'_'+c])
    save(e.HERE/'heldout.json',dict(source=sha(__file__),method=sha(e.__file__),offset=sha(path),offset_train_only=True,rows=rows,unmatched=miss,requested=len(pairs)*3,summary=summary,order=['original','interpolated_height','opposite_sign'],note='Raw004 to raw194, offsets are interpolated from adjacent training times. Same SIFT, spatial sampling and categories as epipolar.py. No camera fitting.'))
if __name__=='__main__':main()
