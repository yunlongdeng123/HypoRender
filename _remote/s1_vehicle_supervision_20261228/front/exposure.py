"""Count expected F1/F2 hits on the original Z05 schedule. No new branch steps."""
from pathlib import Path
import json,hashlib,numpy as np
root=Path('/root/autodl-tmp/_wsjob')
b=Path(__file__).resolve().parent
d=root/b.parent.name/'front'
base=root/'s1_h35_20261227/coord/trials/z1/job'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'manifest.json')==sha(b/'manifest.json')
r=json.loads((d/'manifest.json').read_bytes())
times={i:[] for i in r['train']}
files=[base/n/'steps.jsonl' for n in ('formal_R','formal_SH')]
step=0
for src in files:
    for line in src.open():
        rec=json.loads(line);step+=1
        assert step==rec['step'] and rec['raw'] in times
        if rec['camera_name']=='CAM_FRONT':times[rec['raw']].append(step)
assert step==5000 and all(times.values())
moments=[600,1200,2000,5000]
frames={}
for i in r['train']:
    name=f'{i:03d}_CAM_FRONT.npz'
    assert sha(d/name)==r['files'][name]
    with np.load(d/name) as z:
        groups={'all':np.ones(len(z['pix']),bool)}
        groups.update({r['actor_names'][str(n)]:z['actor']==n for n in np.unique(z['actor'])})
        frames[i]={k:np.array([m.sum(),(m&z['anchor']).sum()]) for k,m in groups.items()}
groups={}
for a,v in r['groups'].items():
    hits={i:f[a] for i,f in frames.items() if a in f}
    assert sum(hits.values()).tolist()==[v['negative'],v['anchor']]
    ranked=sorted(hits,key=lambda i:(-hits[i][1],-hits[i][0],i))
    top=[dict(raw=i,negative=int(hits[i][0]),anchor=int(hits[i][1]),first_step=times[i][0]) for i in ranked[:5]]
    groups[a]=dict(top_anchor_frames=top,expected_hits={s:sum(v*sum(x<=s for x in times[i]) for i,v in hits.items()).tolist() for s in moments})
result=dict(sampler='Z05 original, before interventions. With replacement across epochs. Cumulative pixel visits [F1,F2] including repeats. Not evidence of a benefit.',groups=groups,sha256={str(p):sha(p) for p in [*files,b/'manifest.json',Path(__file__)]})
data=(json.dumps(result,indent=1)+'\n').encode()
out=b/'exposure.json'
if out.exists():assert out.read_bytes()==data
else:out.write_bytes(data)
print(groups['all'],sha(out))
