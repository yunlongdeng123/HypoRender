"""Rebuild the viewer from frozen receipts and two lossless crop panels."""
from pathlib import Path
import sys,hashlib,json,statistics
src=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
doc=json.loads((out/'measure.json').read_bytes())
assert doc['step']==20000
for f,h in doc['code'].items():assert sha(src/f)==h
rows=doc['rows']
assert [(r['cam'],r['i']) for r in rows]==[(c,i) for c,start in [(1,167),(2,55)] for i in range(start,start+7)]
a,b=[r for r in rows if r['i'] in (172,58)]
for r,n,full in [(a,196,212),(b,209,209)]:
    assert sha(out/r['file'])==r['hash']
    d=r['result']['upper']
    assert d['n']==n and d['support']['unknown']==n and r['result']['original']['n']==full
    assert d['majority']==n and d['mae_native']<.5
for r in rows:
    m=r['result']['near']
    assert m['support']['unknown']==m['n'] and m['before']>m['after'] and m['high_bg']>0
    assert r['top']['clipped']==0 and m['mae_native']<2
def stats(c):
    seq=[r for r in rows if r['cam']==c]
    ms=[r['result']['near'] for r in seq]
    n=sum(z['high_bg'] for z in ms)
    def avg(z):return round(sum(v['high_bg']*z(v) for v in ms)/n,8)
    return dict(pixels=sum(v['n'] for v in ms),valid=n,prior=avg(lambda x:x['paired_rgb']['G10']),now=avg(lambda x:x['before']),
        removed=avg(lambda x:x['after']),omni=avg(lambda x:x['paired_rgb']['Omni40']))
rays=[b for r in rows for b in r['lidar']]
assert len(rays)==57 and all(b['ground'] and b['weight']>.5 for b in rays)
def depth(s):
    return {name:statistics.median(abs(b[name]-b['measured']) for b in s) for name in ('joint_m','target_m','removed_m')}
assert not any(r['lidar'] for r in rows if r['cam']==1)
doc['depth']=depth(rays)
doc['summary']=[stats(1),stats(2)]
print(doc['depth'],doc['summary'])
page=(src/'view.html').read_text('utf8')
assert page.count('__DATA__')==1
page=page.replace('__DATA__',json.dumps(doc,separators=(',',':'),allow_nan=False,sort_keys=True))
(out/'index.html').write_bytes(page.encode())
print(sha(out/'index.html'))
