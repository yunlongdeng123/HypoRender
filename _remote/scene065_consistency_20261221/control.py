"""Use the real pair's signed RGB difference as an exposure/appearance control."""
from geometry import D,A,read,save,check,sha,require,SIDES,aliases
from evaluate import catalog,frames
import numpy as np
from pathlib import Path
import sys

def interp(image,xy):
    x,y=xy.astype('d').T
    i=x.astype(int); j=y.astype(int)
    a=(x-i)[:,None]; b=(y-j)[:,None]
    return (1-a)*((1-b)*image[j,i]+b*image[j+1,i])+a*((1-b)*image[j,i+1]+b*image[j+1,i+1])

def main(tag):
    path=D/tag/'all/results.json'
    data=read(path)
    book,extra=catalog([Path(p) for p in data['extra']])
    require([*extra]==data['routes'][3:],'route order')
    controls=[]
    for i in data['raws']:
        ims=frames(book,extra,i)
        with np.load(D/f'motion/{i:03}.npz') as g:
            for c,pair in SIDES.items():
                p=g[pair]
                if not len(p):
                    continue
                residual=np.stack([interp(a,p[:,:2])-interp(b,p[:,2:4]) for a,b in zip(ims[1],ims[c])],1)
                for label in np.unique(p[:,4]):
                    valid=p[:,4]==label
                    group=aliases.get(label,'static')
                    core=valid&(p[:,5]>0)
                    r=residual[valid]
                    controls.append(dict(raw=i,pair=pair,group=group,n=len(r),
                        real_delta_error=np.mean(abs(r-r[:,:1]),axis=(0,2)).tolist(),
                        exact_mae=np.mean(abs(r),axis=(0,2)).tolist(),
                        core_n=int(core.sum()),
                        core_mae=np.mean(abs(residual[core]),axis=(0,2)).tolist() if core.any() else None))
    require(all(tuple(a[k] for k in ('raw','pair','group','n'))==tuple(b[k] for k in ('raw','pair','group','n'))
                for a,b in zip(data['rows'],controls,strict=True)),'different support')
    save(D/tag/'control.json',dict(result_sha=sha(check(path)),script=sha(check(__file__)),rows=controls))
    print('PASS',len(controls))

if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'paired')

