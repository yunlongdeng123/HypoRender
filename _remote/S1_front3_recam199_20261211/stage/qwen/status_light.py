"""Read persisted progress only; no numerical or GPU imports."""
from pathlib import Path
import json,time
q=Path(__file__).resolve().parent
sections={}
for section in ('smoke','smoke_replay','run'):
    records=[]
    for path in (q/section/'groups/C').glob('*/*.json'):
        item=json.loads(path.read_bytes())
        if item.get('status')=='prediction_complete':records.append(item)
    grouped={}
    for r in records:grouped.setdefault(r['job']['raw'],[]).append(r)
    sections[section]=dict(predictions=len(records),complete_pairs=sorted(k for k,v in grouped.items() if len(v)==2),new_calls=sum(r.get('generated_here',True) for r in records),new_seconds=sum(r.get('seconds',0) for r in records),average_call_seconds=sum(r.get('seconds',0) for r in records if r.get('generated_here',True))/max(1,sum(r.get('generated_here',True) for r in records)),latest=sorted([dict(raw=r['job']['raw'],layer=r['job']['layer'],seconds=r.get('seconds',0)) for r in records],key=lambda r:(r['raw'],r['layer']=='a20'))[-4:])
out=dict(unix=time.time(),sections=sections,composite_raws=sorted(int(p.parent.name) for p in (q/'run/exports/C').glob('*/provenance.json')))
print(json.dumps(out,ensure_ascii=False,indent=2))
