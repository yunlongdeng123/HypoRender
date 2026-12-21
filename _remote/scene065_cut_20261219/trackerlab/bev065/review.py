"""Create the standalone browser's small numeric records on the instance."""
import json,sys,hashlib
from pathlib import Path
p,q,out=map(Path,sys.argv[1:])
for f in ('summary.json','replay.json'):
    if (p/f).read_bytes()!=(q/f).read_bytes():raise ValueError(f+' differs between replays')
summary=json.loads((p/'summary.json').read_bytes())
r=json.loads((p/'replay.json').read_bytes())
def js(o):return json.dumps(o,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))
assert hashlib.sha256(js(r).encode()).hexdigest()==summary['replay_sha']
for name in ('evaluate.py','physics.py','plan_controller.py','verify_geom.py'):
    path=Path(__file__).resolve().parent/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['sha256']['trackerlab/bev065/'+name]
r['plans']=summary['plans']
r['cases']={}
for key,c in summary['cases'].items():
    r['cases'][key]={k:c[k] for k in ['end','hit','min_a17_m','right_end_m','end_mps']}
for key,t in r['traces'].items():
    assert len(t['ego'])==r['cases'][key]['end']+1
    if key.split('_')[1] in ('follow','rear1'):
        other=r['traces'][key.split('_')[0]+'_rear2']
        assert t['ego'][:-1]==other['ego'][:len(t['ego'])-1]
g='const BEV='+js(r)+';\n'
out.write_text(g,encoding='utf8')
print(len(g),len(r['cases']),len(r['traces']))