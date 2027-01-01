"""Compare visibility and existing removal checks for the fixed 14-track sample."""
from pathlib import Path
import math,json,hashlib,statistics
H=Path(__file__).resolve().parent
N=Path('/root/autodl-tmp/_wsjob/s1_geometry_20261231')
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def measure(name,proof,keys):
    base=N/name
    f=N/(name+'_contributions.json')
    d=read(f)
    assert sha(f)==proof['dense'] and sha(base/'manifest.json')==proof['manifest']
    assert d['checkpoint']==proof['checkpoint'] and len(d['rows'])==597 and d['updates']==0
    assert d['code']==sha(H.parent/'s1_geometry_20261231/pixel_audit.py')
    raw=d['rows'];cams=read(base/'manifest.json')['cameras'];obs={}
    assert len(cams)==3
    for r in keys:
        k=f"{r['raw']:03d}_{cams.index(r['camera'])}"
        a=r['actor'];row=raw[k]['actors'].get(a[1:])
        if row is None:continue
        assert abs(sum(row[j] for j in ('own','static','other','environment'))-1)<.001
        obs.setdefault(a,{})[k]=row
    assert len(obs)==14
    def means(rows):
        return dict(n=len(rows),**{k:statistics.mean(r[k] for r in rows.values()) for k in ['own','static','other','environment','majority']})
    by_actor={k:means(rows) for k,rows in obs.items()}
    probes={}
    for k,x in raw.items():
        if 'probe' in x:
            v=x['probe']
            assert sha(N/(name+'_probes')/(k+'.png'))==v['sha256']
            probes[k]=v
    assert len(probes)==11
    body={k:v for k,v in read(base/'manifest.json').items() if k in ['static_points','dynamic_points']}
    return obs,dict(by_actor=by_actor,minimum=min(t['own'] for t in by_actor.values()),counts=body,
        valid=sum(t['n'] for t in by_actor.values()),own=statistics.mean(t['own'] for t in by_actor.values()),
        black79=obs['a3']['079_0'],probes=probes,outside_max=max(v['outside'] for v in probes.values()),
        outside_mean=statistics.mean(v['outside'] for v in probes.values()),sha=sha(f))
def main():
    p=N/'cohort/keys.json'
    assert sha(p)=='acf1ca15a1a808bb6f4486c3c18da0bdc943c91d1b2e2e04b14100cdf88f534f'
    keys=read(p)
    assert len(keys)==2079
    x,a=measure('F10',read(N/'fit1/F10.json'),keys)
    y,b=measure('F20',read(N/'review20/F20.json'),keys)
    assert {k:{i:v['pixels'] for i,v in q.items()} for k,q in x.items()}=={k:{i:v['pixels'] for i,v in q.items()} for k,q in y.items()}
    assert {k:v['actor'] for k,v in a['probes'].items()}=={k:v['actor'] for k,v in b['probes'].items()}
    data=dict(G10=a,F20=b,keys=sha(p),source=sha(Path(__file__)))
    f=H/'ownership.json'
    blob=(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
    for k in ['G10','F20']:print(k,{x:y for x,y in data[k].items() if x not in ['probes','by_actor']})
if __name__=='__main__':main()
