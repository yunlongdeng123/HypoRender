"""Assemble the local interactive paired-view diagnostic. Images reside in the external figures folder."""
from pathlib import Path
import json,hashlib,statistics
base=Path(__file__).resolve().parent
def get(name):return json.loads((base/'diagnosis'/(name+'.json')).read_bytes())
def text(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
def assemble():
    stages=['20000']+(['25000'] if (base/'diagnosis/opacity_25000.json').exists() else [])
    tags=['real']+['Z'+n[:2] for n in stages]+['Omni']
    crops={t:get('crops_'+t)['rows'] for t in tags}
    for name,r in crops['real'].items():
        for t in tags:
            q=crops[t][name];file=base/'figures'/q['file']
            assert q['xy']==r['xy'] and q['usable']==r['usable']
            assert hashlib.sha256(file.read_bytes()).hexdigest()==q['sha']
            if t!='real':del q['xy']
    payload=dict(plan=get('planning/contract'),crops=crops,tags=tags,stages=stages,data={},allocation=get('allocation_'+stages[-1]))
    for n in stages:
        t='Z'+n[:2]
        im=get('images/controls_'+n)
        surf=get('surface/surface_'+n)
        pose=get('pose/sparse_'+n)
        shifts=get('pose/correlation_'+n)
        op=get('opacity_'+n)
        assert op['reference']['trial']==pose['inputs']['trial']==payload['allocation']['stages'][n]['checkpoint']
        stats={}
        for a in ['a3','a17']:
            names=[k for k,q in crops['real'].items() if q['actor']==a]
            s=surf['groups'][a]
            st={tag:[crops[tag][k] for k in names] for tag in tags}
            cross=[k for k in names if all(crops[tag][k]['px'] is not None for tag in ['real',t,'Omni'])]
            tot=sum(q['usable'] for q in st[t])
            assert tot==s['n']
            beams=s['good']
            assert beams==[sum(q['depth'][u] for q in st[v]) for v,u in [(t,'both'),(t,'solo'),('Omni','both')]]
            assert beams[1]==pose['groups'][a]['variants']['stock']['both']
            stats[a]=dict(n=tot,frames=names,common=len(cross),reg={tag:dict(ok=sum(q['px'] is not None for q in st[tag]),
              avg=statistics.mean(crops[tag][k]['px'] for k in cross) if cross else None) for tag in ('real',t,'Omni')},
              depth={k:s[k] for k in ['good','paired','omni_only_solo_success','omni_only_core','omni_only_camera_fail','solo_median_good']},
              right=s['right']['omni_only_failed'],front=s['front']['omni_only_failed'],
              variants={key:val['both'] for key,val in pose['groups'][a]['variants'].items()},
              shift=shifts['groups'][a]['global_center'],unified=get("pose/common_raster_"+n)["groups"][a],opacity=op['groups'][a],
              color=im['groups'][a]['summaries'])
        payload['data'][n]=dict(actors=stats,images={r['name']:r for r in im['rows']},levels=op['levels'],
          control=op['groups']['control'],observations=surf['proof']['train_views'])
    return payload
if __name__=='__main__':
    v=assemble()
    h=(base/'focus.template.html').read_text(encoding='utf-8')
    assert h.count('__FOCUS__')==1
    (base/'vehicles.html').write_text(h.replace('__FOCUS__',text(v)),encoding='utf-8')
    print('vehicles',v['stages'])
