"""Soft birth then physical displacement. 32 RGB steps at equal points per arm."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common_probe import *
from preserve import bifurcate,share
def main(tag):
    group='left_only'
    b,m,actor,cache,data=context(tag,group)
    values={k[0]:{} for _,k,*_ in data}
    parent={};stats={'passes':[]};warm=[None,None]
    n=len(cache[0])
    sel=np.argsort(-cache[2]*cache[3],kind='stable')[:n//4]
    log(tag,'start',len(sel))
    for mode,d in [('soft',0.),('p2',.2),('p4',.4),('p6',.6),('tied',0.)]:
        if d:
            child,ids=p.parts(cache,d)
            assert np.array_equal(ids[n:],sel)
        frames=[];err=rgb=zero=0.;mass=[]
        for rec,key,body,native,gt in data:
            t=key[0]
            cloud=project(child if d else cache,b,m,key,actor,rec['xyxy'])
            A,B,T,R=c.sparse(cloud,body)
            if not d:
                if mode=='soft':
                    parent[t]=T,R
                    C,de=bifurcate(A,B,sel)
                    err=max(err,de)
                else:C=share(A,sel)
                col=cloud[:,11:14]
                inherited=C@np.concatenate([col,col[sel]])
                diff=255*(inherited-A@col)
                rgb=max(rgb,float(np.max(np.abs(diff))))
                base=native.astype('f')+diff
                zero+=int(np.count_nonzero(image(base)!=native))
                assert rgb<.002 and zero==0
                # The inherited color term cancels exactly in real arithmetic.
                base=native.astype('f')
            else:
                T0,R0=parent[t]
                active=(T<.99)&(T0<.99)
                gain=np.divide(1-T0,1-T,out=np.zeros_like(T),where=active)
                base=native+255*(R*gain[:,None]-R0*active[:,None])
                A.data*=np.repeat(gain,np.diff(A.indptr))
                C=A
                values[t][mode+'_0']=image(base)
                if mode in ('p2','p6'):
                    prev=read(BASE/f'physical_left_only_{tag}.json')
                    assert prev['order'][0]=='native'
                    where=prev['order'][1:].index(('small' if mode=='p2' else 'split')+'_0')
                    assert np.array_equal(values[t][mode+'_0'],np.load(p.OUT/f'physical_left_only_{tag}_{t}.npy',mmap_mode='r')[where])
            assert C.shape==(len(native),n+len(sel))
            mass.append(float(C.data.sum(dtype='d')/(1-parent[t][0]).sum(dtype='d')))
            frames.append((t,C,gt.astype('f')-base,base))
            del A,B,C
        log(tag,mode,'weights',sum(z[1].nnz for z in frames))
        for side in (0,1):
            if mode=='soft':
                start=fit(frames,side,None,{8:'soft_8'},values);warm[side]=start
                fit(frames,side,start,{8:'soft_16',24:'soft_32'},values)
            elif mode=='tied':
                a=fit(frames,side,None,{16:'tied_16',32:'tied_32'},values)
                assert np.max(np.abs(a[sel]-a[n:]))<.001
            else:
                warm[side]=fit(frames,side,warm[side],{8:mode+'_warm'},values)
                if mode=='p6':fit(frames,side,None,{8:'p6_cold8',16:'p6_cold16',32:'p6_cold32'},values)
                elif mode=='p2':fit(frames,side,None,{16:'p2_cold16'},values)
                elif mode=='p4':fit(frames,side,None,{24:'p4_cold24'},values)
        stats['passes'].append(dict(name=mode,shift=d,n=n,k=len(sel),mass=float(np.mean(mass)),
            max_sum_error=err,max_rgb_error=rgb,changed_u8=zero))
        del frames
        log(tag,mode,'finished')
    emit(tag,group,'ramp',values,stats,[Path(__file__),H/'preserve.py'])
if __name__=='__main__':start(sys.argv[2]);main(sys.argv[1])
