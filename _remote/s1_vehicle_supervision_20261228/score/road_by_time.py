"""Disaggregate the 890 paired returns and the corrected road proxy by instant."""
from bridge import *
import numpy as np
k.single()
sys.path.insert(0,str(k.HERE))
import road5 as r
def main(t):
    configure(t)
    v=arm(t)
    d=r.d
    grids=d.grids(d.load_meta())
    out={}
    for i in d.FOUR:
        aa=[]
        for j in (1,3):
            m=grids[i,j][r.previous.CONVENTIONS['primary']]
            fields=r.sample(v,i,d.CAM[j])
            aa.append((m,fields))
        beam,l,h=np.intersect1d(aa[0][0]['beam'],aa[1][0]['beam'],assume_unique=True,return_indices=True)
        result={}
        for name,(z,alpha) in d.LAYERS.items():
            cols=[]
            for (m,f),ix in zip(aa,(l,h)):
                x,y=m['x'][ix],m['y'][ix];ref=m['z'][ix]
                a=f[alpha][y,x];dz=f[z][y,x]-ref
                cov=a>=.5;ok=cov&(abs(dz)<=.15+.025*ref)
                cols.append(np.stack([ok,cov,(cov&~ok&(dz<0)),(cov&~ok&(dz>0))]))
            flags=np.stack(cols)
            result[name]=dict(n=len(beam),covered=int(flags[:,1].all(0).sum()),good=int(flags[:,0].all(0).sum()),camera=flags.sum(-1).tolist())
        out[int(i)]=result
    summary=read(HERE/'records'/(t+'.json'))
    for name in d.LAYERS:
        for key in ('n','covered','good'):
            assert sum(v[name][key] for v in out.values())==summary['road'][name][key]
    proxy=read(X/'records'/t/'dual.json')
    assert sha(X/'records'/t/'dual.json')==summary['source_files']['dual']
    report=dict(source=sha(__file__),label=t,summary=sha(HERE/'records'/(t+'.json')),fields=['good','covered','early','late'],road=out,
        delete_a3=[dict(raw=row['raw'],camera=row['camera'],**row['new']) for row in proxy['rows']])
    save(HERE/f'time/{t}.json',report)
    print(t,[(i,x['static']['n'],x['static']['good'],x['visible']['good'],x['static']['covered']) for i,x in out.items()])
if __name__=='__main__':main(sys.argv[1])
