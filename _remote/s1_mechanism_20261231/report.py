"""Build a portable local report from the verified lightweight records and four samples."""
from pathlib import Path
import json,hashlib,sys
H=Path(__file__).resolve().parent
OUT=Path(sys.argv[1]).resolve()
if any(OUT.glob('*_left_*.npy')) or OUT==H:
    raise SystemExit('Use a separate report directory with four verified WebP samples')
OUT.mkdir(parents=True,exist_ok=True)
def read(name):return json.loads((H/name).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
doc=read('mechanism.json')
files=read('evidence.json')['files']
for name,h in files.items():
    p=H/name
    assert sha(p)==h,name
    if name.endswith('.json'):(OUT/name).write_bytes(p.read_bytes())
(OUT/'evidence.json').write_bytes((H/'evidence.json').read_bytes())
shots=read('samples.json')
for r in shots['rows']:assert sha(OUT/r['file'])==r['sha256']
rows=[]
for r in shots['rows']:
    a=r['actor']
    ph=read('physical_left_only_'+a+'.json')
    th=read('temporal_left_only_'+a+'.json')
    for x,y in zip(ph['rows'],th['rows']):
        assert x['raw']==y['raw']
        vals=dict(zip(ph['order'],x['lp']))
        t=dict(zip(th['order'],y['lp']))
        rows.append([a,x['raw'],*map(lambda v:round(v,6),
             [vals['native'],x['omni'],vals['clone_0'],vals['split_0'],vals['ordered_0'],
              vals['clone_64'],vals['split_64'],vals['ordered_64'],t['inter_all'],t['block_all']])])
def trim(x):
    if isinstance(x,float):return round(x,8)
    if isinstance(x,list):return [trim(z) for z in x]
    if isinstance(x,dict):return {k:trim(v) for k,v in x.items() if k not in ('sums','pairs','closed')}
    return x
d=dict(results=trim(doc['left_only']),comp=trim(doc['left_paired']['all']),img=shots,rows=rows)
s=(H/'report.html').read_text(encoding='utf-8')
assert s.count('%%DATA%%')==1
(OUT/'index.html').write_text(s.replace('%%DATA%%',json.dumps(d,separators=(',',':'))),encoding='utf-8')
print(OUT,len(rows))
