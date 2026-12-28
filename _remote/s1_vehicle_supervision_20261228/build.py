"""Build the offline scene-065 supervision report from lightweight evidence."""
import json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
old=H.parent/'s1_h35_20261227'
def read(p):return json.loads(p.read_bytes())
def file(p):return read(H/(p+'.json'))
arms=['A','F1','F2','S1','S2','S3']
guide={
 'A':('原始监督','A'),
 'F1':('撤销正前错误动态负项','A'),
 'F2':('撤销正前静态几何锚点','A'),
 'S1':('隔离侧前偏远标签','A'),
 'S2':('再补侧前空白深度','S1'),
 'S3':('再回填已隔离位置','S2')}
def main():
    series={}
    for k in arms:
        if not (H/f'beam/{k}.json').exists():continue
        b=file('beam/'+k);s=file('score/records/'+k)
        assert s['manifest']==b['manifest']
        if k!='A':assert s['reference']==guide[k][1]
        assert len(s['units'])==54 and len(b['units'])==48
        groups={}
        for label,v in s['groups'].items():
            q=b['groups'][label]
            assert q['n']==v['n'] and q['surface']['hit']==v['good']
            groups[label]={m:v[m] for m in ('good','covered','n','owner_dominant','rate_by_actor','rate_by_unit','mae','residual','success','eligible','le2','px_mean','px_p95','alt_good','paired_A','paired_px','paired_omni','gain','lost')}
            groups[label].update({m:q[m] for m in ('surface','solo_surface','solo_only','own_hit','omni','paired_A') if m!='paired_A'},rays_A=q['paired_A'])
        rows={r['name']:r for r in s['units']}
        for name,m in b['units'].items():
            r=rows[name];r.update(omni=m['omni'],solo=m['solo_surface']['hit'],solo_only=m['solo_only'])
            assert r['good']==m['surface']['hit']
        series[k]=dict(label=guide[k][0],ref=guide[k][1],scores=groups,photo=s['photo'],static=s['static'],road=s['road'],units=rows,images=b['figures'])
    for tag in ['real','Omni']:
        hist=read(old/'diagnosis'/f'crops_{tag}.json')['rows']
        for key,v in hist.items():
            a=series['A']['images'][key]
            assert v['xy']==a['xy']
            a[tag]=v['file']
            if tag=='Omni':
                a['omniCodes']=v['depth']['class']
                assert v['good']==series['A']['units'][key]['omni']
    summary=file('decision') if (H/'decision.json').exists() else {'head':'先检验监督是否改善双目深度','details':'对照组已复算。仅展示完成训练、评测和逐束复核的组别。'}
    gr=file('gradient_summary')
    assert gr['input']==hashlib.sha256((H/'gradients.json').read_bytes()).hexdigest()
    sw=file('layers/switches')['pairs']['S2_S3']
    for name,base in series['A']['images'].items():
        a,b=[series[k]['images'][name]['codes'] for k in ('S2','S3')]
        assert all(len(v)==len(base['xy'][0]) for v in (*a,*b))
        assert sum(i==j=='4' and min(k,l)>='4' and max(k,l)>'4' for i,j,k,l in zip(*a,*b))==sw[name]['lost'][0]
    obj=dict(series=series,guide=guide,summary=summary,grad=gr['groups'])
    raw=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (H/'index.html').write_bytes((H/'page.html').read_text(encoding='utf8').replace('/*DATASET*/',raw).replace('/*APP*/',(H/'app.js').read_text(encoding='utf8')).encode('utf8'))
    print(list(series),len(raw))
if __name__=='__main__':main()
