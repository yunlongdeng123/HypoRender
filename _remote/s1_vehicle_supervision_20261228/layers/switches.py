"""Count registration-independent matched depth changes, conditioned on solo passes."""
import readout as rd
import numpy as np
from pathlib import Path
def cells(x,y,m):
    u=x['ok'].all(1)
    v=y['ok'].all(1)
    a=x['sh'].all(1)
    b=y['sh'].all(1)
    def cross(j):
        return [int((m&j&c).sum()) for c in [a&b,a&~b,~a&b,~a&~b]]
    def calc(q,z,t):
        assert (q['ok'][t]).all()
        t=t[:,None] & ~z['ok']
        k=t&z['far']&z['sh']&q['sh']
        def med(j):
            vals=j[k]
            return None if not len(vals) else round(float(np.median(vals)),6)
        return dict(views=int(t.sum()),far=int((t&z['far']).sum()),near=int((t&z['near']).sum()),
            weak=int((t&~z['covered']).sum()),stable_solo_far=int(k.sum()),
            alpha=med(z['solo_alpha']-q['solo_alpha']),owner=med(z['owner']-q['owner']),
            static=med(z['static']-q['static']),other=med(z['weights'][:,:,2]-q['weights'][:,:,2]),
            scene_m=med(z['z']-q['z']),solo_m=med(z['solo_z']-q['solo_z']))
    lost=cross(u&~v)
    gain=cross(~u&v)
    assert sum(gain)-sum(lost)==int((m&v).sum())-int((m&u).sum())
    return dict(n=int(m.sum()),lost=lost,gain=gain,net=[b-a for a,b in zip(lost,gain)],
                lost_views=calc(x,y,m&u&~v),gain_views=calc(y,x,m&~u&v))
def main():
    rd.b.configure('S1')
    data={}
    checkpoints={}
    for t in rd.FLOW:
        x,manifest,ck=rd.load(t)
        rd.compute(x)
        data[t]=x
        checkpoints[t]=ck
        q=rd.read(rd.b.HERE/'records'/(t+'.json'))
        assert q['checkpoint']==ck and q['manifest']==manifest
        assert x['ok'].all(1).sum()==q['groups']['all']['good']
        for f in ('gt','actor','beam','name','pair'):
            assert np.array_equal(data['A'][f],x[f])
    out={}
    for a,b in [('A','S2'),('A','S3'),('S1','S2'),('S2','S3')]:
        row={name:cells(data[a],data[b],m) for name,m in rd.groups(data[b]).items()}
        out[a+'_'+b]=row
        print(a,b,row['all']['lost'],row['all']['gain'],row['all']['net'])
    rd.write('switches.json',dict(source=rd.sha(__file__),checkpoints=checkpoints,
       columns=['solo_ok_both','solo_ok_before_only','solo_ok_after_only','solo_fails_both'],
       method='Before/after solo BOTH-camera hits on same beams. Lost/gain when FULL scene BOTH-camera hit flips. Views count failed directions in flipped rays. Medians only on failed directions that are too far and solo in band both times. Deltas = failed minus passed, regardless of time order. Weights are optical, not error fractions.',
       pairs=out))
if __name__=='__main__':
    main()
