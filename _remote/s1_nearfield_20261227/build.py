"""Build the offline viewer from measured summary records."""
from pathlib import Path
import hashlib,json
d=Path(__file__).resolve().parent
def get(k):return json.loads((d/(k+'.json')).read_bytes())
p=get('records/plots')
r=get('records/comparison')
t=get('records/trace')
c=get('control/clip_depth')
for f in p['files']:
 a=d/'figures'/f['file']
 assert a.stat().st_size==f['size'] and hashlib.sha256(a.read_bytes()).hexdigest()==f['sha']
assert c['mask']==t['mask']==get('records/road_check')['mask_sha256']
assert get('training/clone_proof')['certain_clone']==588
assert sum(x['lost50'] for x in c['coverage'].values())==1415
assert [x['dual'] for x in r['samples']]==[[0,0]]*3+[[56,56]]
assert sum(x['n'] for x in r['samples'])==251
assert sum(x['depth']['good'][2] for x in p['ref'].values())==204
assert sum(x['n'] for x in c['metrics']['primary'].values())==21518
a=dict(samples=r['samples'],photo=r['photo'],pairs=r['pairs'],trace=t,plots=p,coverage=c['coverage'],depth=c['metrics']['primary'])
out=(d/'report.html').read_text(encoding='utf8').replace('__DATA__',json.dumps(a,separators=(',',':'),allow_nan=False))
(d/'index.html').write_bytes(out.encode('utf8'))
print('built',len(out))
