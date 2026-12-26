"""Measure point-count repeatability on the unchanged prefix. No new optimizer steps."""
from launch import *
def ana(x,y):
    n=min(len(x),len(y))
    a=x[:n];b=y[:n]
    assert trace(a)==trace(b) and a[0]['step']==5001
    data=dict(n=n,first=a[0]['step'],last=a[-1]['step'])
    for k in ['static_points','dynamic_points','loss']:
        zz=[(l['step'],l[k],r[k]) for l,r in zip(a,b) if l[k]!=r[k]]
        data[k]=dict(first=zz[0] if zz else None,steps=len(zz),max_delta=max([abs(v-u) for _,u,v in zz]+[0]),
                     last=[a[-1][k],b[-1][k]])
    return data
if __name__=='__main__':
    paths=[s/t for s,t in ((OLD_RUN,'10k/job/formal_SH'),(G,'F10/job/formal_SH'),(OLD_RUN,'engineering/smoke'),(G,'engineering/smoke'))]
    d,f,ds,fs=(rows(p) for p in paths)
    n=min(len(ds),len(fs))
    assert n==801 and len(d)==len(f)==5000
    out={k:ana(u,v) for k,u,v in [('D_F',d,f),('D_Dsmoke',d,ds[:n]),('F_Fsmoke',f,fs[:n]),('smokes',ds,fs)]}
    for k,v in out.items():print(k,v['static_points'],v['dynamic_points']['steps'])
    save(A/'records/F10/repeat.json',dict(comparisons=out,files={str(p):sha(p/'steps.jsonl') for p in paths},source=sha(__file__)))

