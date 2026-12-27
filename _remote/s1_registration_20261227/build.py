from pathlib import Path
import csv,json,hashlib
B=Path(__file__).resolve().parent
def get(s):return json.loads((B/s).read_bytes())
reg=get('records/registration.json')
depth=get('records/depth.json')
road=get('road/road_960.json')
pose=get('records/pose.json')
checks=get('records/checks.json')
keys=['real','D15','H15','Omni']
out=[]
with (B/'cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['raw','pair','actor','points','usable','method','success','px_success_only','dx_forward','dy_forward','forward_peak','forward_margin','forward_sd','forward_fail','dx_reverse','dy_reverse','reverse_peak','reverse_margin','reverse_sd','reverse_fail','mae_m','depth_ok_beams','paired_depth_count'])
    for r in reg['rows']:
        n=r['name']
        v={k:r[k] for k in ['raw','actor','name','pair','side','n','usable']}
        out.append(v)
        if 'metrics' not in r:
            w.writerow([r['raw'],r['pair'],r['actor'],r['n'],r['usable'],'ineligible']+['']*17)
            continue
        d=depth['units'][n]
        v.update(d=d,pose=pose['rows'][n],solo=checks['rows'][n]['solo_mae_unfiltered'],m=[])
        for j,name in enumerate(keys):
            x=r['metrics'][name];v['m'].append({k:x[k] for k in ['f','r','ok','px']})
            info=[]
            for key in ['f','r']:
                t=x[key];info += [*t['xy'],t['peak'],t['margin'],t['texture'],'+'.join(t['why'])]
            w.writerow([r['raw'],r['pair'],r['actor'],r['n'],r['usable'],name,x['ok'],x['px'] if x['ok'] else '',*info,d['mae'][j-1] if j else '',d['good'][j-1] if j else '',d['joint'] if j else ''])
q=[v for v in out if 'm' in v]
assert [sum(r['m'][j]['ok'] for r in q) for j in range(4)]==[47,32,31,41]
assert len(q)==48 and len(out)==54 and len([r for r in q if all(x['ok'] for x in r['m'])])==28
assert sum(r['d']['n'] for r in q)==6359 and sum(r['d']['joint'] for r in q)==6351
assert [sum(r['d']['good'][j] for r in q) for j in range(3)]==[3802,3751,5023]
assert len(get('records/figures.json'))==55
payload=json.dumps(dict(rows=out,road=road),ensure_ascii=False,separators=(',',':'),allow_nan=False)
page=(B/'report.html').read_text(encoding='utf-8').replace('__PAYLOAD__',payload)
(B/'index.html').write_bytes(page.encode('utf-8'))
print('built',len(page),len(q))
