"""Complete the 32-step budget at zero and small physical displacement."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common_probe import *
def main(tag):
    group='left_only'
    b,m,actor,cache,data=context(tag,group)
    values={k[0]:{} for _,k,*_ in data};orig={}
    prev=read(BASE/f'physical_left_only_{tag}.json')
    for k,d in [('clone',0.),('small',.2)]:
        child,ids=p.parts(cache,d);frames=[]
        for rec,key,body,native,gt in data:
            t=key[0]
            if t not in orig:
                orig[t]=sp.render(project(cache,b,m,key,actor,rec['xyxy']),body)
            T0,R0=orig[t]
            cloud=project(child,b,m,key,actor,rec['xyxy'])
            A,B,T,R=c.sparse(cloud,body);del B
            active=(T<.99)&(T0<.99)
            gain=np.divide(1-T0,1-T,out=np.zeros_like(T),where=active)
            base=native+255*(R*gain[:,None]-R0*active[:,None])
            A.data*=np.repeat(gain,np.diff(A.indptr))
            where=prev['order'][1:].index(k+'_0')
            assert np.array_equal(image(base),np.load(p.OUT/f'physical_left_only_{tag}_{t}.npy',mmap_mode='r')[where])
            frames.append((t,A,gt.astype('f')-base,base))
        log(tag,k,'weights')
        for side in (0,1):fit(frames,side,None,{32:k+'_32'},values)
        log(tag,k,'done')
        del frames,A
    emit(tag,group,'more',values,dict(steps=32),[Path(__file__)])
if __name__=='__main__':start(sys.argv[2]);main(sys.argv[1])
